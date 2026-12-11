"""Compare the non-neural candidate detectors on identical splits.

Saves scores for every document to artifacts/scores/<name>.npy and a summary to
artifacts/compare.json.
"""
import json
import sys
import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, Sets, fold, load_docs, load_features, metrics, ood_dev_summary  # noqa: E402

SCORES = ART / "scores"
SCORES.mkdir(exist_ok=True)

docs = load_docs()
dense, counts, names = load_features(docs)
sets = Sets(docs)
y = sets.label
train = sets.where("train")
val = sets.where("val")
groups = np.array([d["group"] for d in docs])

# Equal total weight per class.
w = np.where(y == 1, 0.5 / y[train].mean(), 0.5 / (1 - y[train].mean())).astype(np.float64)

results = {}


def report(name, score, size_kb, note=""):
    np.save(SCORES / f"{name}.npy", score)
    r = {k: metrics(score, p, n) for k, (p, n) in sets.report_sets().items()}
    sel = ood_dev_summary(score, sets)
    results[name] = {"size_kb": size_kb, "note": note, "eval": r, "ood_dev": sel}
    print(f"\n== {name}  ({size_kb} KB) {note}", flush=True)
    for k, m in r.items():
        print(f"   {k:24} auc={m['auc']:.4f}  tpr@1%={m['tpr@1%fpr']:.3f}  tpr@5%={m['tpr@5%fpr']:.3f}")
    print(f"   OOD dev: mean auc={sel['mean_auc']:.4f} worst={sel['worst_auc']:.4f} "
          f"mean tpr@1%={sel['mean_tpr@1%fpr']:.3f}")
    (ART / "compare.json").write_text(json.dumps(results, indent=1))


# 1. Stylometric / statistical features, linear ---------------------------------
scaler = StandardScaler().fit(dense[train])
Z = np.clip(scaler.transform(dense), -8, 8)
lr = LogisticRegression(C=0.3, max_iter=3000).fit(Z[train], y[train], sample_weight=w[train])
report("stylometry_linear", lr.decision_function(Z), 2, f"{len(names)} features")

# 2. Same features, gradient-boosted trees --------------------------------------
t = time.time()
gbm = lgb.train(
    dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=1),
    lgb.Dataset(dense[train], y[train], weight=w[train]),
    num_boost_round=1500,
    valid_sets=[lgb.Dataset(dense[val], y[val], weight=w[val])],
    callbacks=[lgb.early_stopping(60, verbose=False)],
)
report("stylometry_gbdt", gbm.predict(dense, raw_score=True),
       int(gbm.best_iteration * 31 * 7 / 1024), f"{gbm.best_iteration} trees, {time.time() - t:.0f}s")

# 3. Compression-based classification -------------------------------------------
# zlib with 32 KB preset dictionaries drawn from each class of the training data:
# whichever class's dictionaries compress the text better wins.
rng = np.random.default_rng(0)


def make_dicts(label, k=8):
    pool = rng.permutation(train[y[train] == label])
    out, i = [], 0
    for _ in range(k):
        buf = b""
        while len(buf) < 32768:
            buf += docs[pool[i]]["text"].lower().encode()
            i += 1
        out.append(buf[-32768:])
    return out


dicts = {c: make_dicts(c) for c in (0, 1)}


def best_size(data, ds):
    best = 1e18
    for z in ds:
        c = zlib.compressobj(6, zlib.DEFLATED, -15, 8, zlib.Z_DEFAULT_STRATEGY, z)
        best = min(best, len(c.compress(data) + c.flush()))
    return best


comp = np.zeros(len(docs))
evaluated = np.unique(np.concatenate([np.r_[p, n] for p, n in sets.eval_sets().values()]))
t = time.time()
for i in evaluated:
    data = docs[i]["text"].lower().encode()
    comp[i] = (best_size(data, dicts[0]) - best_size(data, dicts[1])) / max(len(data), 1)
report("compression", comp, 512, f"16 x 32KB dictionaries, {1000 * (time.time() - t) / len(evaluated):.1f} ms/doc")

# 4. N-gram language-model likelihood ratio (naive Bayes) -----------------------
X18 = fold(counts, 18)
binary = X18.copy()
binary.data[:] = 1.0


def nb_ratio(rows):
    sub, lab = binary[rows], y[rows]
    a = np.asarray(sub[lab == 1].sum(axis=0)).ravel() + 1.0
    h = np.asarray(sub[lab == 0].sum(axis=0)).ravel() + 1.0
    return np.log(a / a.sum()) - np.log(h / h.sum())


ratio = nb_ratio(train)
n_terms = np.maximum(np.diff(binary.indptr), 1)
report("ngram_naive_bayes", (binary @ ratio) / n_terms, 256, "hashed 2^18, likelihood ratio")
del binary

# 5. Hashed n-gram logistic regression, at several table sizes ------------------


def fit_linear(X, rows, C):
    m = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=200, tol=1e-3)
    m.fit(X[rows], y[rows], sample_weight=w[rows])
    return m


# Pick regularisation on validation data at 2^18.
best = None
for C in (1.0, 4.0, 12.0):
    t = time.time()
    m = fit_linear(X18, train, C)
    a = metrics(m.decision_function(X18), *sets.eval_sets()["val"])
    print(f"   ngram C={C}: val auc {a['auc']:.5f} ({time.time() - t:.0f}s)", flush=True)
    if best is None or a["auc"] > best[0]:
        best = (a["auc"], C, m)
_, C, linear18 = best
report("ngram_linear_2e18", linear18.decision_function(X18), 256, f"int8 weights, C={C}")

for bits in (16, 20):
    X = fold(counts, bits)
    m = fit_linear(X, train, C)
    report(f"ngram_linear_2e{bits}", m.decision_function(X), (1 << bits) // 1024, f"C={C}")
    del X

# 6. Hybrid: trees over linguistic features + out-of-fold n-gram score ----------
# Out-of-fold predictions stop the second stage from trusting scores the first
# stage produced on its own training documents.
oof = linear18.decision_function(X18)
for k, (a, b) in enumerate(GroupKFold(5).split(train, groups=groups[train])):
    m = fit_linear(X18, train[a], C)
    oof[train[b]] = m.decision_function(X18[train[b]])
    print(f"   fold {k + 1}/5", flush=True)
np.save(SCORES / "ngram_oof.npy", oof)

H = np.column_stack([oof, dense])
meta = lgb.train(
    dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=1),
    lgb.Dataset(H[train], y[train], weight=w[train]),
    num_boost_round=1500,
    valid_sets=[lgb.Dataset(H[val], y[val], weight=w[val])],
    callbacks=[lgb.early_stopping(60, verbose=False)],
)
report("hybrid_gbdt", meta.predict(H, raw_score=True), 256 + int(meta.best_iteration * 15 * 7 / 1024),
       f"{meta.best_iteration} trees")

S = StandardScaler().fit(H[train])
HZ = np.clip(S.transform(H), -8, 8)
meta_lr = LogisticRegression(C=0.1, max_iter=3000).fit(HZ[train], y[train], sample_weight=w[train])
report("hybrid_linear", meta_lr.decision_function(HZ), 258, "logistic stacker")
