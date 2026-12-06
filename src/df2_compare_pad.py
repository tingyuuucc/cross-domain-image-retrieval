"""Compare main results with the --pad sensitivity run.

Usage: python src/df2_compare_pad.py --dir eval_out
Reads results_verification{,_pad}.csv and results_retrieval{,_pad}.csv and writes
compare_pad_verification.csv / compare_pad_retrieval.csv. 'ci_overlap' is only a
rough check (overlap of bootstrap CIs), not a significance test.
"""
import argparse, os
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval_out")
    a = ap.parse_args()
    p = lambda f: os.path.join(a.dir, f)
    v, vp = pd.read_csv(p("results_verification.csv")), pd.read_csv(p("results_verification_pad.csv"))
    m = v.merge(vp, on=["model", "tier"], suffixes=("", "_pad"))
    m["auc_delta"] = m.auc_pad - m.auc
    m["ci_overlap"] = ~((m.auc_hi < m.auc_lo_pad) | (m.auc_hi_pad < m.auc_lo))
    out = m[["model", "tier", "auc", "auc_pad", "auc_delta", "ci_overlap"]]
    out.to_csv(p("compare_pad_verification.csv"), index=False)
    print(out.round(3).to_string(index=False))
    r, rp = pd.read_csv(p("results_retrieval.csv")), pd.read_csv(p("results_retrieval_pad.csv"))
    cols = ["recall@1", "recall@5", "recall@10", "mrr",
            "recall@1_viewpoint1", "recall@1_viewpoint2", "recall@1_viewpoint3"]
    mr = r[["model"] + cols].merge(rp[["model"] + cols], on="model", suffixes=("", "_pad"))
    mr.to_csv(p("compare_pad_retrieval.csv"), index=False)
    print(mr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
