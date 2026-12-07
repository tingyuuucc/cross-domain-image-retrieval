# Robustness checks on the SAME pairs as df2_eval.py (reads eval_pairs.csv, so nothing is re-sampled):
#   (1) common-query analysis: AUC of every tier on the queries that have all four tiers (same query population),
#   (2) cluster bootstrap: resample pair_ids (not single pairs), and paired model differences using the same resamples.
# Run after df2_eval.py (needs eval_out/eval_pairs.csv, items_eval.csv, emb_*.npy):
#   python df2_robust.py --out eval_out            (add --suffix _pad for the padded embeddings)
# Writes eval_out/results_robust{SUF}.csv (AUCs with cluster CIs) and results_robust_diff{SUF}.csv (paired gaps).
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="eval_out")
ap.add_argument("--suffix", default="")
ap.add_argument("--models", default="clip,fashionsiglip,moda")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT, SUF = args.out, args.suffix
MODELS = args.models.split(",")
TIERS = ["easy", "medium", "hard_official", "hard_mined"]
rng = np.random.RandomState(args.seed)

items = pd.read_csv(f"{OUT}/items_eval.csv")
E = {m: np.load(f"{OUT}/emb_{m}{SUF}.npy") for m in MODELS}
P = pd.read_csv(f"{OUT}/eval_pairs.csv")
P = P[P["split"] == "test"].reset_index(drop=True)
P["cluster"] = items["pair_id"].to_numpy()[P["q"].to_numpy()]
sim = lambda Z, a, b: np.einsum("ij,ij->i", Z[np.asarray(a, int)], Z[np.asarray(b, int)])

def auc_of(p, n):
    return roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])

def run(pop_name, d):
    """AUC per model/tier with cluster-bootstrap CI, and paired model gaps from the same resamples."""
    clusters = d["cluster"].unique()
    # per tier: scores, and row indices per cluster
    S = {}
    for t in TIERS:
        dt = d[d[t].notna()].reset_index(drop=True)
        S[t] = dict(cl=dt["cluster"].to_numpy(),
                    sc={m: (sim(E[m], dt["q"], dt["pos"]), sim(E[m], dt["q"], dt[t].astype(int))) for m in MODELS})
        S[t]["by"] = {c: np.where(S[t]["cl"] == c)[0] for c in np.unique(S[t]["cl"])}
    # point estimates
    rows, point = [], {}
    for t in TIERS:
        for m in MODELS:
            point[(m, t)] = auc_of(*S[t]["sc"][m])
    boots = {k: [] for k in point}
    for _ in range(args.boot):
        draw = rng.choice(clusters, size=len(clusters), replace=True)
        for t in TIERS:
            by = S[t]["by"]
            idx = np.concatenate([by[c] for c in draw if c in by])
            for m in MODELS:
                p, n = S[t]["sc"][m]
                boots[(m, t)].append(auc_of(p[idx], n[idx]))
    for (m, t), v in point.items():
        b = np.array(boots[(m, t)])
        rows.append(dict(population=pop_name, model=m, tier=t, n_pairs=len(S[t]["cl"]), n_clusters=len(S[t]["by"]),
                         auc=v, ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
    diffs = []
    for t in TIERS:
        for a, b_ in [("moda", "fashionsiglip"), ("fashionsiglip", "clip"), ("moda", "clip")]:
            if a in MODELS and b_ in MODELS:
                dd = np.array(boots[(a, t)]) - np.array(boots[(b_, t)])
                diffs.append(dict(population=pop_name, tier=t, comparison=f"{a} - {b_}", gap=point[(a, t)] - point[(b_, t)],
                                  ci_lo=np.percentile(dd, 2.5), ci_hi=np.percentile(dd, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(diffs)

common = P.dropna(subset=TIERS).reset_index(drop=True)
print(f"test queries with a positive: {len(P)} | queries with all four tiers: {len(common)} "
      f"({common['cluster'].nunique()} pair_ids; {P['cluster'].nunique()} pair_ids overall)")
res, dif = [], []
for name, d in [("all_queries", P), ("common_queries", common)]:
    r, df_ = run(name, d); res.append(r); dif.append(df_)
res = pd.concat(res); dif = pd.concat(dif)
res.to_csv(f"{OUT}/results_robust{SUF}.csv", index=False); dif.to_csv(f"{OUT}/results_robust_diff{SUF}.csv", index=False)
pd.set_option("display.width", 200)
print("\nAUC with cluster-bootstrap 95% CI\n", res.round(3).to_string(index=False))
print("\nPaired model gaps (same resamples)\n", dif.round(3).to_string(index=False))
c = res[res["population"] == "common_queries"].pivot(index="model", columns="tier", values="auc")[TIERS]
print("\nHardest tier per model on the common queries:\n", c.idxmin(axis=1).to_string())

# Fig. 2 version with the cluster-bootstrap intervals (all queries)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def plot_auc(df, lo_col, hi_col, path, title=None):
    """Grouped bars: ROC-AUC per negative tier, one bar per model, 95% CI whiskers, chance line."""
    TIERS = ["easy", "medium", "hard_official", "hard_mined"]
    MODELS = ["clip", "fashionsiglip", "moda"]
    NICE = {"clip": "CLIP", "fashionsiglip": "FashionSigLIP", "moda": "MODA"}
    COL = {"clip": "#527B9E", "fashionsiglip": "#D9A45B", "moda": "#59958A"}   # muted (Morandi-style) slate blue / ochre / sage; separation checked with the palette validator
    INK, MUTED, GRID = "#3B3A39", "#7A7773", "#ECE9E4"
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#b8b8b8", "text.color": INK})
    fig, ax = plt.subplots(figsize=(5.0, 2.3))
    w, gap = 0.26, 0.03
    centers = np.arange(len(TIERS))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    for j, m in enumerate(MODELS):
        d = df[df["model"] == m].set_index("tier").reindex(TIERS)
        x = centers + (j - 1) * (w + gap)
        ax.bar(x, d["auc"], w, color=COL[m], edgecolor="white", linewidth=1.0, label=NICE[m], zorder=2)
        ax.errorbar(x, d["auc"], yerr=[(d["auc"] - d[lo_col]).clip(lower=0), (d[hi_col] - d["auc"]).clip(lower=0)], fmt="none",
                    ecolor="#4A4846", elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=3)
        for xi, v, hi in zip(x, d["auc"], d[hi_col]):
            ax.text(xi, hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, color=INK, zorder=4)
    ax.axhline(0.5, color="#9A958E", ls=(0, (4, 3)), lw=0.9, zorder=3)
    ax.text(3.5, 0.527, "chance", ha="right", va="bottom", fontsize=6, color=MUTED, style="italic")
    ax.set_xticks(centers)
    ax.set_xticklabels(["Easy", "Medium", "Hard-official", "Hard-mined"], fontsize=7.5)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=7, color=MUTED)
    ax.set_ylabel("ROC-AUC (test)", fontsize=7.5, color=INK)
    ax.tick_params(axis="x", length=0, pad=4); ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              handlelength=1.0, handleheight=1.0, columnspacing=1.6, borderaxespad=0.2)
    if title: ax.set_title(title, fontsize=8, pad=18, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)

plot_auc(res[res["population"] == "all_queries"], "ci_lo", "ci_hi", f"{OUT}/fig_auc_by_tier_cluster{SUF}.png")
