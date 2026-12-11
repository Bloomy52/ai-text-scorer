"""Fit probability calibration and verdict thresholds on validation data, then
evaluate both engines on everything else.

Inputs: scores/core_ts.json (from evaluate.ts), scores/<neural>-int8.npy.
Writes: public/model/{core.json (calibration), enhanced/config.json,
report.json, human_rates.json} and artifacts/results.json.
"""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, ROOT, Sets, load_docs, metrics, wilson  # noqa: E402

NEURAL = sys.argv[1] if len(sys.argv) > 1 else "electra-small"
OUT = ROOT.parent / "public" / "model"
MIN_WORDS = 50
BUCKETS = [(100, 0), (250, 100), (10**9, 250)]  # (maxWords, lower bound)
TARGET_FPR = 0.01      # human text labelled "likely AI"
TARGET_MISS = 0.10     # AI text labelled "likely human"
MIN_DEV = 100          # fewest OOD dev documents per class and length bucket

docs = load_docs()
sets = Sets(docs)
y = sets.label
ts = json.loads((ART / "scores" / "core_ts.json").read_text())
# Training rows are deliberately absent from the shipped-engine scoring pass.
rows = [ts.get(str(d["id"]), {}) for d in docs]
words = np.array([r.get("words", 0) for r in rows])
english = np.array([r.get("english", False) for r in rows])
core = np.array([r.get("score", np.nan) for r in rows])
neural = np.load(ART / "scores" / f"{NEURAL}-int8.npy")

usable = lambda r: r[(words[r] >= MIN_WORDS) & english[r]]
val = usable(sets.where("val"))
# Weight classes equally: reported probabilities assume a 50/50 prior.
val_w = np.where(y[val] == 1, 0.5 / y[val].mean(), 0.5 / (1 - y[val].mean()))

# OOD dev pool: the dev half of every out-of-distribution set. Seen-source test
# documents (the human side of "unseen generators") stay out so that the
# seen-source test report is untouched. Each (split, label) gets equal weight
# within its class, so large sets do not drown small ones.
# OOD_FIT=0 sets thresholds on validation data alone, as before.
USE_OOD = os.environ.get("OOD_FIT", "1") != "0"


def dev_pool(exclude=()):
    rows = np.unique(np.concatenate([np.r_[p, n] for p, n in sets.ood("dev").values()]))
    rows = usable(rows[~np.isin(sets.split[rows], ["test", *exclude])])
    w = np.zeros(len(rows))
    for c in (0, 1):
        keys = sorted(set(sets.split[rows][y[rows] == c]))
        for k in keys:
            m = (y[rows] == c) & (sets.split[rows] == k)
            w[m] = 0.5 / len(keys) / m.sum()
    return rows, w


dev, dev_w = dev_pool()
print(f"calibration on {len(val)} validation docs"
      + (f"; thresholds also checked on {len(dev)} OOD dev docs" if USE_OOD else ""))


def logistic(X, rows_y):
    # Calibration stays on validation data: fitting it on the OOD pool as well
    # improved OOD calibration error a little but tripled it in distribution.
    m = LogisticRegression(C=1e4, max_iter=5000).fit(X, rows_y, sample_weight=val_w)
    return m.coef_[0], float(m.intercept_[0])


def wquantile(values, weights, q):
    order = np.argsort(values)
    v, cw = values[order], np.cumsum(weights[order])
    return float(v[np.searchsorted(cw, q * cw[-1])])


def length_term(n):
    return np.log(np.clip(n, 40, 800) / 200)


def thresholds(prob, pool, pool_w, quiet=False):
    """Per-length verdict boundaries that meet both targets on validation data
    and, when it has enough documents, on the OOD dev pool."""
    buckets = []
    for max_words, low in BUCKETS:
        m = val[(words[val] <= max_words) & (words[val] > low)]
        human, ai = prob[m][y[m] == 0], prob[m][y[m] == 1]
        t_ai = max(0.5, float(np.quantile(human, 1 - TARGET_FPR)))
        t_human = min(0.5, float(np.quantile(ai, TARGET_MISS)))
        if pool is not None:
            b = (words[pool] <= max_words) & (words[pool] > low)
            for c in (0, 1):
                r = b & (y[pool] == c)
                if r.sum() < MIN_DEV:
                    if not quiet:
                        print(f"  bucket <= {max_words}: only {r.sum()} OOD dev docs of class {c}; validation only")
                elif c == 0:
                    t_ai = max(t_ai, wquantile(prob[pool][r], pool_w[r], 1 - TARGET_FPR))
                else:
                    t_human = min(t_human, wquantile(prob[pool][r], pool_w[r], TARGET_MISS))
        buckets.append({"maxWords": max_words, "human": round(t_human, 4), "ai": round(t_ai, 4)})
    return buckets


def fit_calibration(score):
    L = length_term(words)
    X = np.column_stack([score, L, score * L])
    coef, intercept = logistic(X[val], y[val])
    k = [intercept, *map(float, coef)]
    prob = 1 / (1 + np.exp(-(k[0] + X @ np.array(k[1:]))))
    return {"k": k, "buckets": thresholds(prob, dev, dev_w) if USE_OOD else thresholds(prob, None, None)}, prob


def verdicts(cal, prob):
    """+1 likely AI, -1 likely human, 0 inconclusive."""
    out = np.zeros(len(prob), int)
    for (max_words, low), b in zip(BUCKETS, cal["buckets"]):
        m = (words <= max_words) & (words > low) & (words >= MIN_WORDS) & english
        out[m & (prob >= b["ai"])] = 1
        out[m & (prob < b["human"])] = -1
    return out


# ------------------------------------------------------------------ calibrate
core_cal, core_prob = fit_calibration(core_score := np.nan_to_num(core))
coef, intercept = logistic(np.column_stack([core_score[val], neural[val]]), y[val])
blend = [float(coef[0]), float(coef[1]), intercept]
blended = blend[0] * core_score + blend[1] * neural + blend[2]
enh_cal, enh_prob = fit_calibration(blended)

cfg = json.loads((OUT / "core.json").read_text())
cfg["calibration"] = core_cal
(OUT / "core.json").write_text(json.dumps(cfg))

model_path = OUT / "enhanced" / "model.onnx"
wasm = ROOT.parent / "node_modules" / "onnxruntime-web" / "dist" / "ort-wasm-simd-threaded.wasm"
gz = lambda p: len(gzip.compress(p.read_bytes(), 6))
transfer = gz(model_path) + gz(wasm) + gz(OUT / "enhanced" / "vocab.txt")
(OUT / "enhanced" / "config.json").write_text(json.dumps(
    {"bytes": model_path.stat().st_size, "transferBytes": transfer, "blend": blend, "calibration": enh_cal}))

# ------------------------------------------------------------------- evaluate
SET_NAMES = {
    "test (seen sources)": "Held-out documents, familiar sources",
    "unseen generators": "AI models never seen (Claude, Grok, Kimi)",
    "unseen generator, matched genre": "Unseen model, same genres as the human text",
    "unseen domain": "Writing domain never seen (reviews)",
    "adversarial attacks": "Adversarially modified text",
    "HC3 (unseen source)": "Unseen Q&A corpus (HC3, 2022 ChatGPT)",
    "TextSight 2026 models": "External 2026 benchmark A (TextSight)",
    "WAG 2026 raw AI": "External 2026 benchmark B (WasItAIGenerated)",
    "WAG 2026 paraphrased": "… paraphrased AI text",
    "WAG 2026 humanized": "… AI text run through “humanizer” tools",
}


def ece(prob, rows, bins=10):
    """Expected calibration error with classes reweighted to 50/50."""
    p, t = prob[rows], y[rows]
    w = np.where(t == 1, 0.5 / max(t.mean(), 1e-9), 0.5 / max(1 - t.mean(), 1e-9)) / len(t)
    total, table = 0.0, []
    for i in range(bins):
        m = (p >= i / bins) & ((p < (i + 1) / bins) | (i == bins - 1))
        if m.any():
            conf = float(np.average(p[m], weights=w[m]))
            acc = float(np.average(t[m], weights=w[m]))
            total += w[m].sum() * abs(conf - acc)
            table.append([round(conf, 3), round(acc, 3), int(m.sum())])
    brier = float(np.sum(w * (p - t) ** 2))
    return float(total), brier, table


def evaluate(score, prob, cal):
    v = verdicts(cal, prob)
    out = {}
    for key, (pos, neg) in sets.report_sets().items():
        pos, neg = pos[words[pos] >= MIN_WORDS], neg[words[neg] >= MIN_WORDS]
        m = metrics(score, pos, neg)
        both = np.r_[pos, neg]
        tp, fp = int((v[pos] == 1).sum()), int((v[neg] == 1).sum())
        # Plain 0.5-threshold figures, then the three-way verdict figures.
        pred = prob[both] >= 0.5
        truth = y[both] == 1
        m.update({
            "accuracy@0.5": float(((prob[pos] >= .5).mean() + (prob[neg] < .5).mean()) / 2),
            "precision@0.5": float((pred & truth).sum() / max(pred.sum(), 1)),
            "recall@0.5": float((prob[pos] >= .5).mean()),
            "fpr@0.5": float((prob[neg] >= .5).mean()),
            "detected": float(tp / len(pos)),
            "detected_ci": wilson(tp, len(pos)),
            "false_positives": float(fp / len(neg)),
            "false_positives_ci": wilson(fp, len(neg)),
            "ai_called_human": float((v[pos] == -1).mean()),
            "inconclusive": float((v[both] == 0).mean()),
            "precision_of_ai_verdict": float(tp / max(tp + fp, 1)),
        })
        m["ece"], m["brier"], m["reliability"] = ece(prob, both)
        out[key] = m
    return out


def share(v, rows):
    rows = rows[words[rows] >= MIN_WORDS]
    return {"n": int(len(rows)), "likely_ai": float((v[rows] == 1).mean()),
            "inconclusive": float((v[rows] == 0).mean()), "likely_human": float((v[rows] == -1).mean())}


def breakdowns(prob, cal):
    v = verdicts(cal, prob)
    s = sets.split
    out = {"edited": {}, "human_groups": {}, "length": {}, "generators": {}}
    apt = s == "ext_apteval"
    for label, mask in [
        ("Human original", apt & (sets.tag == "original")),
        ("Human, AI-polished: extremely minor", apt & (sets.tag == "extreme_minor")),
        ("Human, AI-polished: minor", apt & (sets.tag == "minor")),
        ("Human, AI-polished: slight major", apt & (sets.tag == "slight_major")),
        ("Human, AI-polished: major", apt & (sets.tag == "major")),
        ("Human, AI-polished: ≤10% of text", apt & np.isin(sets.tag, ["pct_01", "pct_05", "pct_10"])),
        ("Human, AI-polished: 20–35%", apt & np.isin(sets.tag, ["pct_20", "pct_35"])),
        ("Human, AI-polished: 50–75%", apt & np.isin(sets.tag, ["pct_50", "pct_75"])),
    ]:
        rows = np.flatnonzero(mask)
        if len(rows):
            out["edited"][label] = share(v, rows)
    for label, tag in [("Beemo: human-written answer", "human_written"), ("Beemo: raw AI answer", "ai_raw"),
                       ("Beemo: AI answer edited by a human", "ai_human_edited"),
                       ("Beemo: AI answer edited by GPT-4o", "ai_gpt4o_edited"),
                       ("Beemo: AI answer edited by Llama 3.1", "ai_llama_edited")]:
        rows = np.flatnonzero((s == "ext_beemo") & (sets.tag == tag))
        if len(rows):
            out["edited"][label] = share(v, rows)
    # False positives for specific kinds of human writer.
    # Breakdowns over OOD sets use only the test half (the dev half was fitted on).
    human_ext = (y == 0) & np.isin(s, ["ext_textsight", "ext_wag"]) & (sets.half == "test")
    for dom in sorted(set(sets.domain[human_ext])):
        rows = np.flatnonzero(human_ext & (sets.domain == dom))
        rows = rows[words[rows] >= MIN_WORDS]
        if len(rows) >= 20:
            k = int((v[rows] == 1).sum())
            out["human_groups"][dom] = {"n": int(len(rows)), "false_positives": k / len(rows),
                                        "false_positives_ci": wilson(k, len(rows))}
    test = np.flatnonzero(s == "test")
    for lo, hi in [(50, 100), (100, 200), (200, 400), (400, 10**6)]:
        r = test[(words[test] >= lo) & (words[test] < hi)]
        pos, neg = r[y[r] == 1], r[y[r] == 0]
        out["length"][f"{lo}-{hi if hi < 10**6 else ''}"] = {
            "n": int(len(r)), "auc": float(roc_auc_score(y[r], prob[r])),
            "detected": float((v[pos] == 1).mean()), "false_positives": float((v[neg] == 1).mean())}
    unseen = np.flatnonzero((s == "unseen_gen") & (words >= MIN_WORDS) & (sets.half == "test"))
    for g in sorted(set(sets.generator[unseen])):
        r = unseen[sets.generator[unseen] == g]
        out["generators"][g] = {"n": int(len(r)), "detected": float((v[r] == 1).mean())}
    return out


results = {
    "neural": NEURAL,
    "blend": blend,
    "calibration": {"core": core_cal, "enhanced": enh_cal},
    "engines": {},
}
report = {}
for engine, score, prob, cal in (("core", core_score, core_prob, core_cal),
                                 ("enhanced", blended, enh_prob, enh_cal)):
    ev = evaluate(score, prob, cal)
    results["engines"][engine] = {"eval": ev, **breakdowns(prob, cal)}
    report[engine] = [
        {"set": SET_NAMES[k], "nHuman": m["n_human"], "nAI": m["n_ai"], "auc": round(m["auc"], 4),
         "detected": round(m["detected"], 4), "falsePositives": round(m["false_positives"], 4)}
        for k, m in ev.items() if k in SET_NAMES
    ]
    print(f"\n===== {engine}  thresholds={cal['buckets']}")
    for k, m in ev.items():
        print(f"  {k:32} auc={m['auc']:.3f} acc={m['accuracy@0.5']:.3f} P={m['precision@0.5']:.3f} "
              f"R={m['recall@0.5']:.3f} | caught={m['detected']:.3f} FPR={m['false_positives']:.4f} "
              f"inc={m['inconclusive']:.2f} ece={m['ece']:.3f}")
    for section in ("edited", "human_groups", "length"):
        print(f"  -- {section}")
        for k, r in results["engines"][engine][section].items():
            print("    ", k, {a: round(b, 3) for a, b in r.items() if not isinstance(b, tuple)})

    # How much the OOD threshold check generalises: for each OOD benchmark, refit
    # the thresholds with that benchmark left out of the dev pool, and compare
    # with thresholds from validation data alone.
    rate = lambda c, rows, cls: float((verdicts(c, prob)[rows[words[rows] >= MIN_WORDS]] == cls).mean())
    base = {**cal, "buckets": thresholds(prob, None, None)}
    loo = {}
    for key, (pos, neg) in sets.ood("test").items():
        held = sorted(set(sets.split[np.r_[pos, neg]]) - {"test"})
        c = {**cal, "buckets": thresholds(prob, *dev_pool(held), quiet=True)}
        loo[key] = {"left_out": held,
                    "val_only": {"detected": rate(base, pos, 1), "false_positives": rate(base, neg, 1)},
                    "left_out_pool": {"detected": rate(c, pos, 1), "false_positives": rate(c, neg, 1)},
                    "shipped": {"detected": rate(cal, pos, 1), "false_positives": rate(cal, neg, 1)}}
    results["engines"][engine]["leave_one_out"] = loo
    print("  -- leave one benchmark out (caught / FPR): val-only | without it | shipped")
    for key, r in loo.items():
        f = lambda x: f"{x['detected']:.3f}/{x['false_positives']:.3f}"
        print(f"     {key:32} {f(r['val_only'])} | {f(r['left_out_pool'])} | {f(r['shipped'])}")

# Passage-level localisation inside mixed documents (core model only).
mixed = json.loads((ART / "scores" / "passages.json").read_text())
pl = np.array([m["label"] for m in mixed])
ps = np.array([m["score"] for m in mixed])
pw = np.array([m["words"] for m in mixed])
L = length_term(pw)
k = core_cal["k"]
pp = 1 / (1 + np.exp(-(k[0] + k[1] * ps + k[2] * L + k[3] * ps * L)))
flag = np.zeros(len(pp), bool)
for (max_words, low), b in zip(BUCKETS, core_cal["buckets"]):
    flag |= (pw <= max_words) & (pw > low) & (pp >= b["ai"])
results["passages"] = {"n": len(mixed), "auc": float(roc_auc_score(pl, ps)),
                       "ai_passages_flagged": float(flag[pl == 1].mean()),
                       "human_passages_flagged": float(flag[pl == 0].mean())}
print("\npassages:", results["passages"])

(OUT / "report.json").write_text(json.dumps(report))
(ART / "results.json").write_text(json.dumps(results, indent=1))


# ------------------------------------------------------------- human rates
# For the result page: of the human texts never used for fitting, how many
# score at least s (0-100)? Two pools give a range: familiar sources (the
# seen-source test split) and outside benchmarks (their test halves). Values
# are per mille, by length bucket as the verdict thresholds are.
def at_least(prob, rows):
    scores = np.round(prob[rows] * 100)
    return [int(round(1000 * (scores >= s).mean())) for s in range(101)]


pools = {
    "familiar": usable(np.flatnonzero((sets.split == "test") & (y == 0))),
    "outside": usable(np.unique(np.concatenate([n for _, n in sets.ood("test").values()]))),
}
pools["outside"] = pools["outside"][(y[pools["outside"]] == 0) & (sets.split[pools["outside"]] != "test")]
rates = {}
for engine, prob in (("core", core_prob), ("enhanced", enh_prob)):
    rates[engine] = []
    for max_words, low in BUCKETS:
        bucket = {"maxWords": max_words}
        for name, rows in pools.items():
            rows = rows[(words[rows] <= max_words) & (words[rows] > low)]
            bucket[name] = {"n": int(len(rows)), "perMille": at_least(prob, rows)}
        rates[engine].append(bucket)
(OUT / "human_rates.json").write_text(json.dumps(rates, separators=(",", ":")))
print("human_rates.json:", {e: [(b["maxWords"], b["familiar"]["n"], b["outside"]["n"]) for b in v] for e, v in rates.items()})
