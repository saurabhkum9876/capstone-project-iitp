import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from torch.utils.data import DataLoader, TensorDataset
from src.features import build_features, make_preprocessor

torch.manual_seed(42)
np.random.seed(42)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train["cancelled"].to_numpy()
y_test = test["cancelled"].to_numpy()
freq_counts = train["restaurant_id"].value_counts().to_dict()

tr_df, val_df, y_tr, y_val = train_test_split(train, y_train, test_size=0.20, random_state=42, stratify=y_train)
prep = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(drop_first=True)),
])
X_tr = prep.fit_transform(tr_df).astype(np.float32)
X_val = prep.transform(val_df).astype(np.float32)
X_te = prep.transform(test).astype(np.float32)

class CancelMLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        for layer in [self.fc1, self.fc2, self.out]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)

d_in = X_tr.shape[1]
model = CancelMLP(d_in)
formula_params = (d_in * 64 + 64) + (2 * 64) + (64 * 32 + 32) + (2 * 32) + (32 * 1 + 1)
actual_params = sum(p.numel() for p in model.parameters())
assert formula_params == actual_params, f"{formula_params} != {actual_params}"

pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)), batch_size=256, shuffle=True)
best_val_pr, patience_cnt = -1.0, 0
epoch_rows = []

for epoch in range(1, 61):
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(bx)
    avg_loss = total_loss / len(X_tr)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.tensor(X_val))).numpy()
    val_pr = float(average_precision_score(y_val, val_probs))
    lr_now = optimizer.param_groups[0]["lr"]
    epoch_rows.append((epoch, avg_loss, val_pr, lr_now))
    scheduler.step(val_pr)

    if val_pr > best_val_pr:
        best_val_pr = val_pr
        patience_cnt = 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        patience_cnt += 1
        if patience_cnt >= 8:
            break

reloaded = CancelMLP(d_in)
reloaded.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
reloaded.eval()
model.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
model.eval()
with torch.no_grad():
    diff = torch.max(torch.abs(model(torch.tensor(X_val)) - reloaded(torch.tensor(X_val)))).item()
    assert diff < 1e-6
    test_probs = torch.sigmoid(reloaded(torch.tensor(X_te))).numpy()

thresh = json.load(open("models/cancel_threshold.json"))["threshold"]
preds = (test_probs >= thresh).astype(int)
nn_pr = float(average_precision_score(y_test, test_probs))
nn_rec = float(recall_score(y_test, preds))
nn_prec = float(precision_score(y_test, preds, zero_division=0))
nn_cost = (120.0 * np.sum((y_test == 1) & (preds == 0)) + 15.0 * np.sum((y_test == 0) & (preds == 1))) / len(y_test) * 1000.0

report = [
    "# Part B Stage 3: Neural-Network Challenger\n",
    f"- **Parameter Count (Formula == Actual):** {actual_params}",
    f"- **Test PR-AUC:** {nn_pr:.4f} | **Recall:** {nn_rec:.4f} | **Precision:** {nn_prec:.4f} | **Cost/1k:** INR {nn_cost:.2f}\n",
    "## Training History\n",
    "| Epoch | Train Loss | Val PR-AUC | Learning Rate |",
    "| ---: | ---: | ---: | ---: |",
]
for ep, l_val, pr_val, lr_val in epoch_rows:
    report.append(f"| {ep} | {l_val:.4f} | {pr_val:.4f} | {lr_val:.6f} |")

with open("reports/partB_neural_challenger.md", "w") as f:
    f.write("\n".join(report))

print(f"Stage 3 Neural complete | params={actual_params} | test_pr_auc={nn_pr:.4f} | cost={nn_cost:.2f}")