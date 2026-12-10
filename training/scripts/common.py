"""Shared loading and metrics for training and evaluation."""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"


def load_docs():
    """Corpus metadata (without the `lm` split), ordered by id."""
    docs = []
    with open(ART / "corpus.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            if d["split"] != "lm":
                docs.append(d)
    docs.sort(key=lambda d: d["id"])
    return docs


def load_features(docs):
    """Dense matrix and raw n-gram count CSR (2^20 buckets), row-aligned with docs."""
    meta = json.loads((ART / "features" / "meta.json").read_text())
    if meta.get("countBytes") != 4:
        raise ValueError("Re-extract features with the current extractor before training")
    n_feat = len(meta["features"])
    ids, dense, lens, indices, counts = [], [], [], [], []
    for s in range(meta["shards"]):
        p = lambda name: ART / "features" / f"{s}.{name}"
        ids.append(np.fromfile(p("ids"), np.int32))
        dense.append(np.fromfile(p("dense"), np.float32).reshape(-1, n_feat))
        lens.append(np.fromfile(p("lens"), np.int32))
        indices.append(np.fromfile(p("indices"), np.int32))
        counts.append(np.fromfile(p("counts"), "<u4"))
    ids, dense, lens = map(np.concatenate, (ids, dense, lens))
    indices = np.concatenate(indices)
    counts = np.concatenate(counts)
    indptr = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    X = sp.csr_matrix((counts.astype(np.float32), indices, indptr),
                      shape=(len(ids), 1 << meta["storeBits"]))
    order = np.argsort(ids)
    assert np.array_equal(ids[order], np.array([d["id"] for d in docs])), "features out of sync"
    return dense[order], X[order], meta["features"]


def fold(X, bits):
    """Fold to 2^bits buckets, then log(1+tf) and L2 normalise (as the browser does)."""
    mask = (1 << bits) - 1
    Y = sp.csr_matrix((X.data.copy(), X.indices & mask, X.indptr.copy()),
                      shape=(X.shape[0], 1 << bits))
    Y.sum_duplicates()
    np.log1p(Y.data, out=Y.data)
    norms = np.sqrt(np.asarray(Y.multiply(Y).sum(axis=1)).ravel())
    Y.data /= np.repeat(np.maximum(norms, 1e-12), np.diff(Y.indptr)).astype(np.float32)
    return Y


class Sets:
    """Named evaluation sets as (positive indices, negative indices)."""

    def __init__(self, docs):
        self.label = np.array([d["label"] for d in docs])
        self.split = np.array([d["split"] for d in docs])
        self.source = np.array([d["source"] for d in docs])
        self.tag = np.array([d["tag"] for d in docs])
        self.domain = np.array([d["domain"] for d in docs])
        self.generator = np.array([d["generator"] for d in docs])

    def where(self, split):
        return np.flatnonzero(self.split == split)

    def eval_sets(self):
        s, y = self.split, self.label
        test_h = np.flatnonzero((s == "test") & (y == 0))
        pick = lambda m: np.flatnonzero(m)
        out = {
            "val": (pick((s == "val") & (y == 1)), pick((s == "val") & (y == 0))),
            "test (seen sources)": (pick((s == "test") & (y == 1)), test_h),
            "unseen generators": (pick(s == "unseen_gen"), test_h),
            "unseen generator, matched genre": (
                pick(s == "unseen_gen_genre"), pick((s == "test") & (y == 0) & (self.source == "hape"))),
            "unseen domain": (pick((s == "unseen_domain") & (y == 1)), pick((s == "unseen_domain") & (y == 0))),
            "adversarial attacks": (pick((s == "attack") & (y == 1)), pick((s == "attack") & (y == 0))),
            "HC3 (unseen source)": (pick((s == "ext_hc3") & (y == 1)), pick((s == "ext_hc3") & (y == 0))),
        }
        ts_h = pick((s == "ext_textsight") & (y == 0) & (self.domain != "literature_publicdomain"))
        out["TextSight 2026 models"] = (pick((s == "ext_textsight") & (y == 1)), ts_h)
        wag_h = pick((s == "ext_wag") & (y == 0))
        out["WAG 2026 raw AI"] = (pick((s == "ext_wag") & (self.domain == "ai_raw")), wag_h)
        out["WAG 2026 paraphrased"] = (pick((s == "ext_wag") & (self.domain == "ai_paraphrase")), wag_h)
        out["WAG 2026 humanized"] = (pick((s == "ext_wag") & (self.tag == "humanized")), wag_h)
        return out


def metrics(score, pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    p = np.r_[score[pos], score[neg]]
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "n_ai": int(len(pos)), "n_human": int(len(neg)),
        "auc": float(roc_auc_score(y, p)),
        "tpr@1%fpr": float(tpr[fpr <= 0.01].max()),
        "tpr@5%fpr": float(tpr[fpr <= 0.05].max()),
    }
