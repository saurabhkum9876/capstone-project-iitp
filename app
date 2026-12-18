# app/main.py
from contextlib import asynccontextmanager
import json, os, time
from typing import Literal
import chromadb
from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from guardrails.input_guard import inspect_input
from guardrails.output_guard import sanitize_output
from mlops.monitoring import ServiceMonitor
from src.features import ALL_MODEL_FEATURES

state = {}
monitor = ServiceMonitor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["eta_pipe"] = joblib.load("models/eta_pipeline.joblib")
    state["cancel_pipe"] = joblib.load("models/cancel_pipeline.joblib")
    state["threshold"] = json.load(open("models/cancel_threshold.json"))["threshold"]
    state["rag_threshold"] = 0.35
    if os.path.exists("chroma_store"):
        try:
            client = chromadb.PersistentClient(path="chroma_store")
            state["collection"] = client.get_collection("help_center")
            state["embedder"] = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            state["collection"] = None
    else:
        state["collection"] = None
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    order_id: int = Field(default=999999)
    customer_id: int = Field(default=1)
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., gt=0)
    rider_load: float = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def root():
    return {"message": "Zomato Order Intelligence Platform API is running."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "eta_model": "XGBRegressor_v1",
        "cancel_model": "CancelClassifier_v1",
        "cancel_threshold": state["threshold"],
        "features": ALL_MODEL_FEATURES,
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    df = pd.DataFrame([req.model_dump()])
    pred = float(state["eta_pipe"].predict(df)[0])
    lat = (time.perf_counter() - t0) * 1000.0
    monitor.record("/predict/eta", "eta-v1.0", round(pred, 4), 1.0, lat)
    return {"eta_minutes": round(pred, 4), "model_version": "eta-v1.0"}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    df = pd.DataFrame([req.model_dump()])
    prob = float(state["cancel_pipe"].predict_proba(df)[0, 1])
    flag = int(prob >= state["threshold"])
    lat = (time.perf_counter() - t0) * 1000.0
    monitor.record("/predict/cancel-risk", "cancel-v1.0", flag, prob, lat)
    return {
        "cancel_probability": round(prob, 6),
        "flag": flag,
        "threshold": state["threshold"],
        "model_version": "cancel-v1.0",
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    t0 = time.perf_counter()
    guard_in = inspect_input(req.question)
    if guard_in["blocked"]:
        lat = (time.perf_counter() - t0) * 1000.0
        monitor.record("/support/ask", "rag-v1.0", "refused_input_guard", 0.0, lat)
        return {
            "answer": guard_in["message"],
            "refused": True,
            "sources": [],
            "guardrail": guard_in,
        }

    refusal = "I don't have information about that. Please contact support."
    if state.get("collection") is None:
        return {"answer": refusal, "refused": True, "sources": [], "guardrail": guard_in}

    q_emb = state["embedder"].encode([req.question], normalize_embeddings=True).tolist()
    res = state["collection"].query(query_embeddings=q_emb, n_results=3)
    top_sim = 1.0 - float(res["distances"][0][0])
    if top_sim < state["rag_threshold"]:
        lat = (time.perf_counter() - t0) * 1000.0
        monitor.record("/support/ask", "rag-v1.0", "refused_low_sim", top_sim, lat)
        return {"answer": refusal, "refused": True, "sources": [], "guardrail": guard_in}

    raw_answer = f"Based on policy {res['documents'][0][0]}"
    safe_answer = sanitize_output(raw_answer)
    lat = (time.perf_counter() - t0) * 1000.0
    monitor.record("/support/ask", "rag-v1.0", "answered", top_sim, lat)
    return {
        "answer": safe_answer,
        "refused": False,
        "sources": res["ids"][0],
        "guardrail": guard_in,
    }