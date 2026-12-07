"""Inter-annotator agreement for the manual label-noise audit.

1) Make a blind label sheet for a second annotator (no tier, no product ids, no labels):
   python src/df2_audit_agreement.py --template results/audit_100.csv --out audit_annotator2.csv
2) After the second annotator fills in the sheet, compare:
   python src/df2_audit_agreement.py --a results/audit_100.csv --b audit_annotator2.csv

Labels: 1 = same product, 0 = different product, unsure (or u).
Reports percent agreement, Cohen's kappa (3 classes and same-vs-not-same) and lists disagreements.
"""
import argparse
import pandas as pd

COL = "same_product_by_eye (1/0/unsure)"


def norm(s):
    s = str(s).strip().lower()
    if s in ("1", "1.0"): return "same"
    if s in ("0", "0.0"): return "different"
    if s.startswith("u"): return "unsure"
    return "missing"


def kappa(x, y):
    n = len(x)
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template"); ap.add_argument("--out", default="audit_annotator2.csv")
    ap.add_argument("--a"); ap.add_argument("--b")
    g = ap.parse_args()
    if g.template:
        df = pd.read_csv(g.template, dtype=str)
        pd.DataFrame({"audit_id": df["audit_id"], COL: ""}).to_csv(g.out, index=False)
        print("wrote", g.out, "(blind sheet,", len(df), "rows)")
        return
    a = pd.read_csv(g.a, dtype=str); b = pd.read_csv(g.b, dtype=str)
    ca = [c for c in a.columns if c.startswith("same_product")][0]
    cb = [c for c in b.columns if c.startswith("same_product")][0]
    a = a.rename(columns={ca: "lab_a"}); b = b.rename(columns={cb: "lab_b"})
    m = a[["audit_id", "tier", "lab_a"]].merge(b[["audit_id", "lab_b"]], on="audit_id")
    m["a"] = m["lab_a"].map(norm); m["b"] = m["lab_b"].map(norm)
    if (m.a == "missing").any() or (m.b == "missing").any():
        print("WARNING: missing labels:", int((m.a == "missing").sum()), int((m.b == "missing").sum()))
    x, y = list(m.a), list(m.b)
    po, k = kappa(x, y)
    print(f"n={len(m)}  agreement={po:.3f}  Cohen kappa (3 classes)={k:.3f}")
    xs = ["same" if v == "same" else "not_same" for v in x]
    ys = ["same" if v == "same" else "not_same" for v in y]
    po2, k2 = kappa(xs, ys)
    print(f"same vs not-same: agreement={po2:.3f}  kappa={k2:.3f}")
    print("\nconfusion (rows = annotator A, cols = annotator B)")
    print(pd.crosstab(m.a, m.b))
    for t, gg in m.groupby("tier"):
        print(f"{t}: agreement {(gg.a == gg.b).mean():.3f} (n={len(gg)})")
    d = m[m.a != m.b][["audit_id", "tier", "a", "b"]]
    print(f"\n{len(d)} disagreements:"); print(d.to_string(index=False))
    print("\nannotator B 'same' count:", int((m.b == "same").sum()),
          "| 'same' or 'unsure':", int(m.b.isin(["same", "unsure"]).sum()))


if __name__ == "__main__":
    main()
