# Qualitative figure: one exact match and one official lookalike for the same consumer query, with each model's cosine
# similarity and rank. Run after df2_eval.py:   python df2_examples.py --out eval_out
#
# Two examples are shown and labelled with how they were chosen (so the figure is not cherry-picked silently):
#   (A) RANDOM   : a random test query that has a hard-official lookalike (fixed seed).
#   (B) CONTRAST : a test query where the models disagree: at least one model ranks the lookalike above the exact match,
#                  while the best model (last in --models) ranks the exact match first. Falls back to the largest
#                  rank gap if no such query exists.
# Ranks are among ALL shop items of the test split (1 = most similar).

import argparse
import numpy as np, pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="eval_out")
ap.add_argument("--models", default="clip,fashionsiglip,moda")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT, MODELS = args.out, args.models.split(",")
items = pd.read_csv(f"{OUT}/items_eval.csv")
pairs = pd.read_csv(f"{OUT}/eval_pairs.csv")
pairs = pairs[(pairs["split"] == "test") & pairs["hard_official"].notna()].reset_index(drop=True)
E = {m: np.load(f"{OUT}/emb_{m}.npy") for m in MODELS}
G = np.where(((items["split"] == "test") & (items["source"] == "shop")).to_numpy())[0]

def rank_of(Z, q, item):
    s = Z[G] @ Z[q]
    return int((s > Z[item] @ Z[q]).sum()) + 1

rows = []
for r in pairs.itertuples():
    q, pos, lk = int(r.q), int(r.pos), int(r.hard_official)
    d = {"q": q, "pos": pos, "lk": lk}
    for m in MODELS:
        d[f"sim_pos_{m}"] = float(E[m][q] @ E[m][pos]); d[f"sim_lk_{m}"] = float(E[m][q] @ E[m][lk])
        d[f"rank_pos_{m}"] = rank_of(E[m], q, pos); d[f"rank_lk_{m}"] = rank_of(E[m], q, lk)
    rows.append(d)
R = pd.DataFrame(rows)
rng = np.random.RandomState(args.seed)
A = R.iloc[int(rng.randint(len(R)))]
best = MODELS[-1]
mid = MODELS[1] if len(MODELS) > 2 else MODELS[0]          # a fashion-specific model that is not the best one
near = (R[f"rank_pos_{mid}"] <= 20) & (R[f"rank_lk_{mid}"] <= 20)
cand = R[((R[f"rank_lk_{mid}"] < R[f"rank_pos_{mid}"]) & near & (R[f"rank_pos_{best}"] == 1)).to_numpy()]
if len(cand):
    B = cand.iloc[int(rng.randint(len(cand)))]
    how_b = f"CONTRAST: {mid} ranks the lookalike above the exact match (both in its top 20); {best} ranks the exact match first"
else:
    gap = sum((R[f"rank_pos_{m}"] - R[f"rank_lk_{m}"]).abs() for m in MODELS)
    B = R.loc[gap.idxmax()]; how_b = "CONTRAST (fallback): largest rank disagreement between models"
print("selection rule used for B:", how_b, "| candidates:", len(cand))
sel = [("A: random", A), ("B: contrast", B)]
sel_text = {"A: random": "random test query that has an official lookalike", "B: contrast": how_b}
pd.DataFrame([dict(label=l, how_selected=sel_text[l], **x.to_dict()) for l, x in sel]).to_csv(f"{OUT}/examples_selected.csv", index=False)

crop = lambda i: Image.open(f"{OUT}/crops/{int(items.loc[int(i), 'crop_id'])}.jpg")


NICE = {"clip": "CLIP", "fashionsiglip": "FashionSigLIP", "moda": "MODA"}


def draw(path, figsize, fs, title, dpi):
    fig, axs = plt.subplots(2, 3, figsize=figsize)
    for r, (label, x) in enumerate(sel):
        for c, (i, ttl, key) in enumerate([(x.q, "Consumer query", None), (x.pos, "Exact match (same product)", "pos"),
                                           (x.lk, "Lookalike (same pair id, other style)", "lk")]):
            a = axs[r, c]; a.imshow(crop(i)); a.set_xticks([]); a.set_yticks([])
            a.set_title(ttl, fontsize=fs)
            if key:
                a.set_xlabel("\n".join(f"{NICE.get(m, m)}: cos {x[f'sim_{key}_{m}']:.3f}, rank {int(x[f'rank_{key}_{m}']):,}" for m in MODELS), fontsize=fs)
        axs[r, 0].set_ylabel(label, fontsize=fs + 1, fontweight="bold")
    if title:
        plt.suptitle("Exact match vs official lookalike (rank among all test-split shop items; 1 = most similar)", fontsize=fs + 1)
    plt.tight_layout(h_pad=3.0 if title else 3.2, w_pad=0.6); plt.savefig(path, dpi=dpi); plt.close()


draw(f"{OUT}/fig_examples.png", (10, 9), 8, True, 200)
# compact version sized for a two-column paper (use as a full-width figure, about 7.1 in wide)
draw(f"{OUT}/fig_examples_report.png", (7.1, 5.4), 7, False, 300)
print(pd.DataFrame([x for _, x in sel]).T.round(3).to_string())
print("\nsaved:", f"{OUT}/fig_examples.png", f"{OUT}/fig_examples_report.png", f"{OUT}/examples_selected.csv")
