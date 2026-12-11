"""
Stock Price Prediction: will Google's stock close higher tomorrow?

Compares three classic machine learning models (KNN, Decision Tree and
Logistic Regression) on real daily Google (GOOG) prices from Yahoo Finance,
Aug 2004 to Oct 2008.

Run:  python stock_prediction.py
Outputs go to the outputs/ folder (charts + results.json).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42

# 1. Load the data ---------------------------------------------------------
df = pd.read_csv("data/GOOG_daily_2004_2008.csv", parse_dates=["date"]).sort_values("date")
df = df.set_index("date")

# 2. Feature engineering -----------------------------------------------------
# Every feature uses only information available at today's close,
# so the model never "sees the future".
close = df["adj_close"]
ret = close.pct_change()

feat = pd.DataFrame(index=df.index)
for lag in range(1, 6):                       # returns of the last 5 days
    feat[f"ret_lag{lag}"] = ret.shift(lag - 1)
feat["ma5_ratio"] = close / close.rolling(5).mean() - 1    # price vs 1-week average
feat["ma20_ratio"] = close / close.rolling(20).mean() - 1  # price vs 1-month average
feat["volatility10"] = ret.rolling(10).std()               # how jumpy the stock is
feat["volume_change"] = df["volume"].pct_change()
feat["day_range"] = (df["high"] - df["low"]) / df["close"]  # intraday swing

# Target: 1 if tomorrow's close is higher than today's, else 0
target = (close.shift(-1) > close).astype(int)

data = feat.assign(target=target).iloc[:-1].dropna()
X, y = data.drop(columns="target"), data["target"]

# 3. Chronological split (no shuffling: we train on the past, test on the future)
split = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 4. Models ------------------------------------------------------------------
models = {
    "KNN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

results = {}
# Baseline: always predict the most common class seen in training
majority = int(y_train.mode()[0])
base_pred = np.full(len(y_test), majority)
results["Baseline (always predict majority)"] = {
    "accuracy": accuracy_score(y_test, base_pred),
    "precision": precision_score(y_test, base_pred, zero_division=0),
    "recall": recall_score(y_test, base_pred, zero_division=0),
    "f1": f1_score(y_test, base_pred, zero_division=0),
}

preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    preds[name] = p
    results[name] = {
        "accuracy": accuracy_score(y_test, p),
        "precision": precision_score(y_test, p, zero_division=0),
        "recall": recall_score(y_test, p, zero_division=0),
        "f1": f1_score(y_test, p, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, p).tolist(),
    }

# 5. Simple trading check: buy only on days the model says "up" ----------------
test_returns = close.pct_change().shift(-1).loc[X_test.index]
strategy = {"Buy and hold": float((1 + test_returns).prod() - 1)}
for name, p in preds.items():
    strategy[name] = float((1 + test_returns * p).prod() - 1)

# 6. Report ------------------------------------------------------------------
print(f"Data: {len(df)} trading days, {df.index[0].date()} to {df.index[-1].date()}")
print(f"Train: {len(X_train)} days to {X_train.index[-1].date()} | "
      f"Test: {len(X_test)} days from {X_test.index[0].date()}")
print(f"Share of 'up' days in test set: {y_test.mean():.1%}\n")
print(f"{'Model':38s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
for name, r in results.items():
    print(f"{name:38s} {r['accuracy']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}")
print("\nReturn over the test period if you only hold on predicted 'up' days:")
for name, v in strategy.items():
    print(f"  {name:22s} {v:+.1%}")

tree = models["Decision Tree"]
importance = sorted(zip(X.columns, tree.feature_importances_), key=lambda t: -t[1])
print("\nDecision tree: most useful features")
for f_, imp in importance[:5]:
    print(f"  {f_:15s} {imp:.3f}")

json.dump({
    "period": [str(df.index[0].date()), str(df.index[-1].date())],
    "train_days": len(X_train), "test_days": len(X_test),
    "test_start": str(X_test.index[0].date()),
    "up_share_test": float(y_test.mean()),
    "metrics": results, "strategy_return": strategy,
    "tree_importance": [[f_, float(i)] for f_, i in importance],
}, open("outputs/results.json", "w"), indent=2)

# 7. Charts ------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(close.index, close.values, color="#0b1f4b", lw=1.4)
ax.axvspan(X_test.index[0], X_test.index[-1], color="#d4105a", alpha=0.10, label="Test period")
ax.set_title("Google (GOOG) adjusted close, 2004–2008")
ax.set_ylabel("Price (USD)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("outputs/price_history.png", dpi=130); plt.close(fig)

names = list(results.keys())
accs = [results[n]["accuracy"] for n in names]
fig, ax = plt.subplots(figsize=(10, 3.8))
colors = ["#9aa3b8"] + ["#0b1f4b"] * (len(names) - 1)
bars = ax.barh(names[::-1], accs[::-1], color=colors[::-1])
ax.axvline(0.5, color="#d4105a", ls="--", lw=1)
ax.text(0.5, -0.75, " coin flip (50%)", color="#d4105a", fontsize=10)
for b, a in zip(bars, accs[::-1]):
    ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{a:.1%}", va="center")
ax.set_xlim(0.3, 0.65)
ax.set_xlabel("Accuracy on unseen test days")
ax.set_title("Predicting tomorrow's direction: model accuracy")
fig.tight_layout(); fig.savefig("outputs/model_accuracy.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(test_returns.index, ((1 + test_returns).cumprod() - 1) * 100, color="#9aa3b8", lw=2, label="Buy and hold")
for name, c in zip(preds, ["#d4105a", "#2c7be5", "#0b1f4b"]):
    ax.plot(test_returns.index, ((1 + test_returns * preds[name]).cumprod() - 1) * 100, lw=1.6, color=c, label=name)
ax.set_ylabel("Cumulative return (%)")
ax.set_title("If you only held the stock on days each model predicted 'up'")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig("outputs/strategy_returns.png", dpi=130); plt.close(fig)
print("\nCharts saved to outputs/")
