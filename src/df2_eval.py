# Step 2 of 2: build the evaluation pairs and compute verification + retrieval metrics. Needs only numpy/pandas/sklearn/matplotlib.
# Run after df2_embed.py:   python df2_eval.py --out eval_out
#
# Pair verification: every pair is (consumer query, shop item).
#   positive      = same pair_id and same style (same product)
#   easy          = different category
#   medium        = same category, different pair_id, random
#   hard_official = same pair_id, different style, same category (annotation-defined lookalike)
#   hard_mined    = same category, different pair_id, nearest neighbour by DINOv2 (DINOv2 is never scored)
# One positive and one negative per tier per query (fixed seed). Candidates come from the same split.
# The threshold is chosen on val (balanced accuracy averaged over tiers) and applied unchanged to test.
# Retrieval (test split): consumer query -> all shop items of the test split.
#
# Rerun-safe: reads the cached emb_*.npy files, so no re-embedding is needed.

import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="eval_out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--models", default="clip,fashionsiglip,moda")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--suffix", default="", help="e.g. _pad: use emb_<model>_pad.npy (DINOv2 mining stays unchanged so the pairs are identical)")
ap.add_argument("--audit_n", type=int, default=100)
args = ap.parse_args()
OUT = args.out
rng = np.random.RandomState(args.seed)
items = pd.read_csv(f"{OUT}/items_eval.csv")
SUF = args.suffix
E = {m: np.load(f"{OUT}/emb_{m}{SUF}.npy") for m in args.models.split(",")}
E["dinov2"] = np.load(f"{OUT}/emb_dinov2.npy")
assert all(len(v) == len(items) for v in E.values()), "embedding rows do not match items_eval.csv"
MODELS = args.models.split(",")
TIERS = ["easy", "medium", "hard_official", "hard_mined"]

cat = items["category_id"].to_numpy(); pair = items["pair_id"].to_numpy(); sty = items["style"].to_numpy()
prod = items["prod"].to_numpy(); view = items["viewpoint"].to_numpy()
is_q = (items["source"] == "user").to_numpy(); is_s = (items["source"] == "shop").to_numpy()

# ---------------- build pairs per split ----------------
def build_pairs(split):
    sp = (items["split"] == split).to_numpy()
    Q = np.where(sp & is_q)[0]; G = np.where(sp & is_s)[0]
    Gc = G[np.argsort(cat[G], kind="stable")]
    rows = []
    D = E["dinov2"]
    for q in Q:
        pos = G[prod[G] == prod[q]]
        if len(pos) == 0:
            continue
        r = {"q": q, "pos": int(rng.choice(pos))}
        same_cat = G[(cat[G] == cat[q]) & (pair[G] != pair[q])]
        off = G[(pair[G] == pair[q]) & (sty[G] != sty[q]) & (cat[G] == cat[q])]
        diff_cat = G[cat[G] != cat[q]]
        if len(diff_cat): r["easy"] = int(rng.choice(diff_cat))
        if len(same_cat):
            r["medium"] = int(rng.choice(same_cat))
            r["hard_mined"] = int(same_cat[np.argmax(D[same_cat] @ D[q])])
        if len(off): r["hard_official"] = int(rng.choice(off))
        rows.append(r)
    return pd.DataFrame(rows), Q, G

pairs, QG = {}, {}
for s in ["val", "test"]:
    pairs[s], Q, G = build_pairs(s); QG[s] = (Q, G)
    print(f"[{s}] queries with a positive: {len(pairs[s])} | " +
          " ".join(f"{t}={int(pairs[s][t].notna().sum())}" for t in TIERS))
if not SUF:
    pd.concat([pairs[s].assign(split=s) for s in pairs]).to_csv(f"{OUT}/eval_pairs.csv", index=False)

sim = lambda Z, a, b: np.einsum("ij,ij->i", Z[np.asarray(a, int)], Z[np.asarray(b, int)])

def tier_scores(Z, df):
    """positive and negative similarities for every tier (positives restricted to queries that have that tier)."""
    out = {}
    for t in TIERS:
        d = df[df[t].notna()]
        out[t] = (d["q"].to_numpy(), sim(Z, d["q"], d["pos"]), sim(Z, d["q"], d[t].astype(int)))
    return out

def pick_threshold(sc):
    cand = np.unique(np.concatenate([np.concatenate([p, n]) for _, p, n in sc.values()]))
    cand = np.quantile(cand, np.linspace(0, 1, 2001))
    best, bt = -1, 0
    for th in cand:
        ba = np.mean([0.5 * ((p >= th).mean() + (n < th).mean()) for _, p, n in sc.values() if len(p)])
        if ba > best: best, bt = ba, th
    return float(bt)

def boot_ci(fn, n, B):
    idx = rng.randint(0, n, size=(B, n))
    v = np.array([fn(i) for i in idx])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

# ---------------- verification ----------------
rows = []
for m in MODELS:
    Z = E[m]
    th = pick_threshold(tier_scores(Z, pairs["val"]))
    for t, (q, p, n) in tier_scores(Z, pairs["test"]).items():
        if len(p) < 20: continue
        y = np.r_[np.ones(len(p)), np.zeros(len(n))]
        auc = roc_auc_score(y, np.r_[p, n])
        lo, hi = boot_ci(lambda i: roc_auc_score(np.r_[np.ones(len(i)), np.zeros(len(i))], np.r_[p[i], n[i]]),
                         len(p), min(args.boot, 300))
        rows.append(dict(model=m, tier=t, n_pairs=len(p), auc=auc, auc_lo=lo, auc_hi=hi, threshold=th,
                         tpr=float((p >= th).mean()), false_accept=float((n >= th).mean()),
                         balanced_acc=float(0.5 * ((p >= th).mean() + (n < th).mean()))))
ver = pd.DataFrame(rows); ver.to_csv(f"{OUT}/results_verification{SUF}.csv", index=False)
print("\nVERIFICATION (test split, threshold from val)\n", ver.round(3).to_string(index=False))

# ---------------- retrieval ----------------
Q, G = QG["test"]
rrows = []
for m in MODELS:
    Z = E[m]
    S = Z[Q] @ Z[G].T
    order = np.argsort(-S, axis=1)
    top = G[order]
    correct = prod[top] == prod[Q][:, None]
    has = correct.any(1)
    rank = np.where(has, correct.argmax(1) + 1, 0)
    top1 = top[:, 0]
    wrong = has & ~correct[:, 0]
    r = dict(model=m, n_queries=int(has.sum()), gallery=len(G))
    for k in [1, 5, 10]:
        v = (correct[:, :k].any(1))[has]
        r[f"recall@{k}"] = float(v.mean())
        r[f"recall@{k}_lo"], r[f"recall@{k}_hi"] = boot_ci(lambda i, v=v: v[i].mean(), len(v), args.boot)
    r["mrr"] = float((1.0 / rank[has]).mean())
    # what the wrong top-1 looks like
    w = np.where(wrong)[0]
    r["wrong_top1_n"] = int(len(w))
    r["wrong_top1_same_pair_id"] = float((pair[top1[w]] == pair[Q[w]]).mean()) if len(w) else float("nan")
    r["wrong_top1_other_category"] = float((cat[top1[w]] != cat[Q[w]]).mean()) if len(w) else float("nan")
    for v_ in sorted(set(view[Q][has])):
        mk = (view[Q] == v_)[has]
        if mk.sum() >= 30:
            r[f"recall@1_viewpoint{int(v_)}"] = float(correct[has][mk, 0].mean()); r[f"n_viewpoint{int(v_)}"] = int(mk.sum())
    rrows.append(r)
ret = pd.DataFrame(rrows); ret.to_csv(f"{OUT}/results_retrieval{SUF}.csv", index=False)
print("\nRETRIEVAL (test split)\n", ret.round(3).T.to_string())
json.dump({"verification": ver.to_dict("records"), "retrieval": rrows}, open(f"{OUT}/results{SUF}.json", "w"), indent=1)

# ---------------- figures ----------------
NICE = {"clip": "CLIP", "fashionsiglip": "FashionSigLIP", "moda": "MODA"}
fig, ax = plt.subplots(figsize=(5.0, 2.9))
w = 0.8 / len(MODELS)
for j, m in enumerate(MODELS):
    d = ver[ver["model"] == m].set_index("tier").reindex(TIERS)
    x = np.arange(len(TIERS)) + j * w
    ax.bar(x, d["auc"], w, yerr=[d["auc"] - d["auc_lo"], d["auc_hi"] - d["auc"]], capsize=2, label=NICE.get(m, m))
    for xi, v, hi in zip(x, d["auc"], d["auc_hi"]):
        ax.text(xi, hi + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5)
ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="Chance (0.5)")
ax.set_xticks(np.arange(len(TIERS)) + w * (len(MODELS) - 1) / 2); ax.set_xticklabels([t.capitalize().replace("_", "-") for t in TIERS])
ax.set_ylabel("ROC-AUC (test)"); ax.set_ylim(0.0, 1.1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])  # full axis so values below 0.5 stay visible
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
ax.set_title("ROC-AUC by Negative Tier (" + ("Square-Padded" if SUF else "Original") + " Crops)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_auc_by_tier{SUF}.png", dpi=200, bbox_inches="tight"); plt.close()

fig, axs = plt.subplots(1, len(MODELS), figsize=(3.0 * len(MODELS), 2.6), sharey=True)
for a, m in zip(np.atleast_1d(axs), MODELS):
    sc = tier_scores(E[m], pairs["test"])
    a.hist(sc["easy"][1], bins=40, alpha=.5, density=True, label="Positive")
    for t in ["medium", "hard_official", "hard_mined"]:
        if len(sc[t][2]): a.hist(sc[t][2], bins=40, alpha=.4, density=True, label=t.capitalize().replace("_", "-"))
    a.set_title(NICE.get(m, m), fontsize=8); a.set_xlabel("Cosine similarity", fontsize=7)
np.atleast_1d(axs)[0].set_ylabel("Density", fontsize=7); np.atleast_1d(axs)[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_score_hist{SUF}.png", dpi=200); plt.close()

if SUF:
    print("\nsaved variant results with suffix", SUF); raise SystemExit

# ---------------- audit sample: 100 hard-negative pairs to label by hand ----------------
te = pairs["test"]
half = args.audit_n // 2
aud = []
for t, k in [("hard_official", half), ("hard_mined", args.audit_n - half)]:
    d = te[te[t].notna()]
    d = d.iloc[rng.permutation(len(d))[:k]]
    aud += [dict(tier=t, query_crop=int(items.loc[r.q, "crop_id"]), negative_crop=int(items.loc[int(getattr(r, t)), "crop_id"]),
                 query_prod=prod[r.q], negative_prod=prod[int(getattr(r, t))]) for r in d.itertuples()]
aud = pd.DataFrame(aud).sample(frac=1, random_state=args.seed).reset_index(drop=True)
aud.insert(0, "audit_id", range(1, len(aud) + 1)); aud["same_product_by_eye (1/0/unsure)"] = ""
aud.to_csv(f"{OUT}/audit_100.csv", index=False)
from PIL import Image
per = 20
for pg in range(0, len(aud), per):
    sub = aud.iloc[pg:pg + per]
    fig, axs = plt.subplots(4, 10, figsize=(16, 7.4))
    for a in axs.ravel(): a.axis("off")
    for k, r in enumerate(sub.itertuples()):
        rr, cc = divmod(k, 5)
        for j, c in enumerate([r.query_crop, r.negative_crop]):
            a = axs[rr, cc * 2 + j]
            a.imshow(Image.open(f"{OUT}/crops/{c}.jpg")); a.axis("off")
            a.set_title(f"#{r.audit_id} {'query' if j == 0 else 'candidate'}", fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/audit_page{pg // per + 1}.png", dpi=110); plt.close()
print("\nsaved: results_*.csv, results.json, fig_auc_by_tier.png, fig_score_hist.png, audit_100.csv, audit_page*.png")
