"""Summarise the manual label-noise audit (eval_out/audit_100.csv).

Usage: python src/df2_audit_summary.py --csv eval_out/audit_100.csv
Counts same / different / unsure per tier with Wilson 95% intervals.
Single annotator; the audit samples only the two hard tiers.
"""
import argparse, math
import pandas as pd


def wilson(x, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval_out/audit_100.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype=str)
    col = [c for c in df.columns if c.startswith("same_product")][0]
    lab = df[col].fillna("").str.strip().str.lower()
    df["lab"] = lab.map(lambda s: "same" if s == "1" else "different" if s == "0"
                        else "unsure" if s.startswith("u") else "unlabelled")
    groups = list(df.groupby("tier")) + [("ALL", df)]
    for name, g in groups:
        n = len(g)
        s = int((g.lab == "same").sum()); d = int((g.lab == "different").sum())
        u = int((g.lab == "unsure").sum())
        lo, hi = wilson(s, n); lo2, hi2 = wilson(s + u, n)
        print(f"{name:14s} n={n:3d} same={s} different={d} unsure={u} | "
              f"same-rate {s/n:.3f} [{lo:.3f},{hi:.3f}] | "
              f"upper bound (unsure counted as same) {(s+u)/n:.3f} [{lo2:.3f},{hi2:.3f}]")
    if (df.lab == "unlabelled").any():
        print("WARNING: unlabelled rows:", int((df.lab == "unlabelled").sum()))


if __name__ == "__main__":
    main()
