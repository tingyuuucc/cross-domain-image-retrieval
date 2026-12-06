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
