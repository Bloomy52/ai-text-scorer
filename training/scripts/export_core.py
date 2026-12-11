"""Train the selected core model and write the files the browser loads.

Core = hashed n-gram logistic regression (int8, 2^18 buckets) whose score is
combined with 86 linguistic features by gradient-boosted trees.

Writes public/model/{ngram.bin, trees.bin, core.json}.
Requires compare.py to have been run (for the out-of-fold n-gram scores).
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, ROOT, Sets, fold, load_docs, load_features, metrics  # noqa: E402

BITS, C = 18, 12.0
OUT = ROOT.parent / "public" / "model"

docs = load_docs()
dense, counts, names = load_features(docs)
sets = Sets(docs)
y = sets.label
train, val = sets.where("train"), sets.where("val")
w = np.where(y == 1, 0.5 / y[train].mean(), 0.5 / (1 - y[train].mean()))

# ---------------------------------------------------------------- n-gram stage
X = fold(counts, BITS)
linear = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=200, tol=1e-3)
linear.fit(X[train], y[train], sample_weight=w[train])
coef = linear.coef_.ravel()
# Clip the extreme tail before int8 quantisation so common weights keep precision.
limit = np.quantile(np.abs(coef), 0.9995)
scale = limit / 127
q = np.clip(np.round(coef / scale), -127, 127).astype(np.int8)
bias = float(linear.intercept_[0])
ngram_score = X @ (q.astype(np.float32) * np.float32(scale)) + bias
q.tofile(OUT / "ngram.bin")
print("quantised n-gram val", metrics(ngram_score, *sets.eval_sets()["val"]))

# ------------------------------------------------------------------ tree stage
oof = np.load(ART / "scores" / "ngram_oof.npy")
oof_like = ngram_score.copy()
H_train = np.column_stack([oof, dense]).astype(np.float32)
H = np.column_stack([oof_like, dense]).astype(np.float32)
booster = lgb.train(
    dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=1),
    lgb.Dataset(H_train[train], y[train], weight=w[train]),
    num_boost_round=1500,
    valid_sets=[lgb.Dataset(H[val], y[val], weight=w[val])],
    callbacks=[lgb.early_stopping(60, verbose=False)],
)
trees = booster.dump_model(num_iteration=booster.best_iteration)["tree_info"]

# Nodes in pre-order: the left child follows its parent, `right` is a relative offset.
feature, right, value, sizes = [], [], [], []


def f32_floor(t):
    """Largest float32 <= t, so `x <= threshold` is unchanged for float32 x."""
    r = np.float32(t)
    return r if float(r) <= t else np.nextafter(r, np.float32(-np.inf))


def emit(node):
    at = len(feature)
    if "leaf_value" in node:
        feature.append(-1)
        right.append(0)
        value.append(np.float32(node["leaf_value"]))
        return
    assert node["decision_type"] == "<="
    feature.append(node["split_feature"])
    right.append(0)
    value.append(f32_floor(node["threshold"]))
    emit(node["left_child"])
    right[at] = len(feature) - at
    emit(node["right_child"])


for t in trees:
    start = len(feature)
    emit(t["tree_structure"])
    sizes.append(len(feature) - start)

# Layout: values f32[n] | sizes u16[t] | feature i8[n] | right u8[n]
with open(OUT / "trees.bin", "wb") as fh:
    fh.write(np.array(value, np.float32).tobytes())
    fh.write(np.array(sizes, np.uint16).tobytes())
    fh.write(np.array(feature, np.int8).tobytes())
    fh.write(np.array(right, np.uint8).tobytes())

core = booster.predict(H, raw_score=True, num_iteration=booster.best_iteration)
np.save(ART / "scores" / "core.npy", core)

# Typical values per class, for the metrics table and explanations.
stats = {}
for j, name in enumerate(names):
    stats[name] = {
        k: [float(f"{v:.4g}") for v in np.percentile(dense[train[y[train] == label], j], [10, 50, 90])]
        for k, label in (("human", 0), ("ai", 1))
    }

(OUT / "core.json").write_text(json.dumps({
    "ngram": {"bits": BITS, "scale": float(scale), "bias": bias},
    "trees": {"count": len(sizes), "nodes": len(feature)},
    "features": names,
    "stats": stats,
}))
for k, (p, n) in sets.report_sets().items():
    m = metrics(core, p, n)
    print(f"   {k:32} auc={m['auc']:.4f}  tpr@1%={m['tpr@1%fpr']:.3f}")
print({f: (OUT / f).stat().st_size for f in ("ngram.bin", "trees.bin", "core.json", "reflm.bin")})
