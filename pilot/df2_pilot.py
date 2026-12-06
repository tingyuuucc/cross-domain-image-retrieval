# DeepFashion2 mini pilot: consumer-to-shop exact-product matching with CLIP ViT-B/32
# Needs: df2_items.csv (made by df2_stats.py) and validation.zip (reads only the images it needs).
# Install once (Jupyter cell):  !pip install transformers torch pillow matplotlib scikit-learn pandas
#
# NOT TESTED end-to-end by Claude on real data (no GPU / no dataset in the sandbox);
# the data-selection, pair-building and evaluation logic was tested on synthetic data.

import os
# Mac/Anaconda fix: duplicate OpenMP libraries can kill the Jupyter kernel when torch loads.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import ast, getpass, io, itertools, json, random, time, zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

# ---------------- CONFIG ----------------
ITEMS_CSV = "df2_items.csv"                       # same folder as this notebook (or give the full path)
ZIP_PATH = os.environ.get("DF2_ZIP", "validation.zip")
N_PRODUCTS = 300          # sampled products (each has >=1 consumer and >=1 shop item)
MAX_PER_SIDE = 2          # max consumer items / shop items taken per product
MAX_SIBLING = 2           # max shop items taken per sibling style (same pair_id, other style)
SEED = 0
random.seed(SEED); np.random.seed(SEED)

# ---------------- 1. choose products and items ----------------
items = pd.read_csv(ITEMS_CSV, dtype={"image_id": str})
items["bbox"] = items["bbox"].apply(ast.literal_eval)
items = items[items["style"] > 0].reset_index(drop=True)          # style 0 cannot form a positive pair
items["prod"] = items["pair_id"].astype(str) + "_" + items["style"].astype(str)
by_prod = {k: g for k, g in items.groupby("prod")}
shop_by_pair = {k: g for k, g in items[items["source"] == "shop"].groupby("pair_id")}

usable = [p for p, g in by_prod.items() if {"shop", "user"} <= set(g["source"])]
chosen = random.sample(usable, min(N_PRODUCTS, len(usable)))
print(f"usable products: {len(usable)}   sampled: {len(chosen)}")

keep = set()
for p in chosen:
    g = by_prod[p]
    for src in ["user", "shop"]:
        rows = g[g["source"] == src]
        keep.update(rows.sample(min(MAX_PER_SIDE, len(rows)), random_state=SEED).index)
    # sibling shop items: same pair_id, different style, same category  (official lookalikes)
    cat = g[g["source"] == "shop"]["category_id"].iloc[0]
    sib = shop_by_pair[g["pair_id"].iloc[0]]
    sib = sib[(sib["style"] != g["style"].iloc[0]) & (sib["category_id"] == cat)]
    for _, sg in sib.groupby("style"):
        keep.update(sg.sample(min(MAX_SIBLING, len(sg)), random_state=SEED).index)
sel = items.loc[sorted(keep)].reset_index(drop=True)
print(f"selected items: {len(sel)}  (consumer {int((sel.source == 'user').sum())}, shop {int((sel.source == 'shop').sum())})")

# ---------------- 2. read only the needed images from the zip and crop each item ----------------
pw = getpass.getpass("zip password (not stored): ").encode()
zf = zipfile.ZipFile(ZIP_PATH)
stem2name = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: n for n in zf.namelist()
             if n.lower().endswith((".jpg", ".jpeg", ".png"))}
print("images in zip:", len(stem2name))

crops, ok = {}, []
t0 = time.time()
for image_id, g in sel.groupby("image_id"):
    name = stem2name.get(image_id)
    if name is None:
        continue
    try:
        im = Image.open(io.BytesIO(zf.read(name, pwd=pw))).convert("RGB")
    except Exception as e:
        print("could not read", name, type(e).__name__, str(e)[:80])
        continue
    for i, r in g.iterrows():
        x1, y1, x2, y2 = r["bbox"]
        x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(im.width, x2), min(im.height, y2)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            c = im.crop((x1, y1, x2, y2)); c.thumbnail((448, 448))
            crops[i] = c
print(f"cropped {len(crops)} items in {time.time() - t0:.0f}s")
sel = sel.loc[sorted(crops)].reset_index(drop=True)
imgs = [crops[i] for i in sorted(crops)]
if len(imgs) == 0:
    raise SystemExit("No crops were produced: check ZIP_PATH, the password, and the image folder name inside the zip.")

# ===== EMBEDDINGS START =====
import torch
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(1 if device == "cpu" else torch.get_num_threads())

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
def clip_fn(b):
    px = cproc(images=b, return_tensors="pt")["pixel_values"].to(device)
    return clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)

dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino_fn = lambda b: dino(**dproc(images=b, return_tensors="pt").to(device)).pooler_output

@torch.no_grad()
def embed(fn, ims, bs=16):
    out = []
    for i in range(0, len(ims), bs):
        out.append(torch.nn.functional.normalize(fn(ims[i:i + bs]), dim=-1).cpu())
    return torch.cat(out).numpy()

t0 = time.time(); Zc = embed(clip_fn, imgs); t_clip = time.time() - t0
t0 = time.time(); Zd = embed(dino_fn, imgs); t_dino = time.time() - t0
print(f"\ndevice={device}  CLIP: {1000 * t_clip / len(imgs):.1f}s/1000 crops   DINOv2-small: {1000 * t_dino / len(imgs):.1f}s/1000 crops")
if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
# ===== EMBEDDINGS END =====

# ---------------- 3. build pairs ----------------
prod, cat, pair = sel["prod"].to_numpy(), sel["category_id"].to_numpy(), sel["pair_id"].to_numpy()
sty, view = sel["style"].to_numpy(), sel["viewpoint"].to_numpy()
Q = np.where(sel["source"] == "user")[0]          # consumer queries
G = np.where(sel["source"] == "shop")[0]          # shop gallery (sampled products + official lookalikes)
Sd = Zd @ Zd.T                                    # DINOv2 similarity, used ONLY to mine hard negatives

pos = [(q, g) for q in Q for g in G if prod[q] == prod[g]]
tiers = {"easy": [], "medium": [], "hard_official": [], "hard_mined": []}
tier_pos = {k: [] for k in tiers}
for q, g in pos:
    diff_cat = G[cat[G] != cat[q]]
    same_cat_other = G[(cat[G] == cat[q]) & (pair[G] != pair[q])]
    official = G[(pair[G] == pair[q]) & (sty[G] != sty[q]) & (cat[G] == cat[q])]
    cand = {
        "easy": diff_cat,
        "medium": same_cat_other,
        "hard_official": official,
        "hard_mined": same_cat_other,
    }
    for k, c in cand.items():
        if len(c) == 0:
            continue
        n = int(c[np.argmax(Sd[q, c])]) if k == "hard_mined" else int(random.choice(list(c)))
        tiers[k].append((q, n)); tier_pos[k].append((q, g))

sim = lambda a, b: float(Zc[a] @ Zc[b])
print(f"\nconsumer queries: {len(Q)}   shop gallery items: {len(G)}   positive pairs: {len(pos)}")
print("negative pairs per tier:", {k: len(v) for k, v in tiers.items()})

# ---------------- 4. verification: ROC-AUC (positives vs each negative tier) ----------------
res = {}
for k in tiers:
    if len(tiers[k]) < 10:
        print(f"skip {k}: only {len(tiers[k])} pairs"); continue
    ps = [sim(q, g) for q, g in tier_pos[k]]; ns = [sim(q, n) for q, n in tiers[k]]
    res[f"auc_{k}"] = float(roc_auc_score([1] * len(ps) + [0] * len(ns), ps + ns))
print("ROC-AUC (CLIP ViT-B/32), positive vs:", {k: round(v, 3) for k, v in res.items()})

# ---------------- 5. retrieval: consumer query -> shop gallery ----------------
S = Zc[Q] @ Zc[G].T
order = np.argsort(-S, axis=1)
correct = prod[G][order] == prod[Q][:, None]
has_pos = correct.any(1)
for k in [1, 5, 10]:
    res[f"recall@{k}"] = float(correct[has_pos, :k].any(1).mean())
print(f"Recall@1/5/10 = {res['recall@1']:.3f} / {res['recall@5']:.3f} / {res['recall@10']:.3f}"
      f"   ({int(has_pos.sum())} queries, gallery {len(G)} items)")
print("Recall@1 by consumer-query viewpoint (1 no wear, 2 frontal, 3 side/back):")
for v in sorted(set(view[Q])):
    m = (view[Q] == v) & has_pos
    if m.sum() >= 5:
        res[f"recall@1_viewpoint{v}"] = float(correct[m, :1].any(1).mean())
        print(f"   viewpoint {v}: {res[f'recall@1_viewpoint{v}']:.3f}  (n={int(m.sum())})")

# ---------------- 6. outputs ----------------
res.update(n_products=len(chosen), n_queries=int(len(Q)), n_gallery=int(len(G)), n_positive_pairs=len(pos),
           device=device, sec_per_1000_clip=1000 * t_clip / len(imgs), sec_per_1000_dino=1000 * t_dino / len(imgs))
json.dump(res, open("df2_pilot_results.json", "w"), indent=2)

plt.figure(figsize=(6.5, 3.8))
plt.hist([sim(q, g) for q, g in pos], bins=40, alpha=.55, density=True, label="positive")
for k in tiers:
    if len(tiers[k]) >= 10:
        plt.hist([sim(q, n) for q, n in tiers[k]], bins=40, alpha=.45, density=True, label=k)
plt.xlabel("CLIP cosine similarity (consumer item vs shop item)"); plt.ylabel("density"); plt.legend()
plt.title("DeepFashion2 pilot: same product vs different product")
plt.savefig("df2_pilot_hist.png", dpi=150, bbox_inches="tight")

def montage(pairs, fname, title, n=8):
    pairs = pairs[:n]
    fig, ax = plt.subplots(len(pairs), 2, figsize=(3.2, 1.9 * len(pairs)), squeeze=False)
    for r, (a, b) in enumerate(pairs):
        for c, idx in enumerate((a, b)):
            ax[r][c].imshow(imgs[idx]); ax[r][c].axis("off")
        ax[r][0].set_title("consumer query", fontsize=7); ax[r][1].set_title(f"sim={sim(a, b):.2f}", fontsize=7)
    fig.suptitle(title, fontsize=9); plt.tight_layout()
    fig.savefig(fname, dpi=130, bbox_inches="tight"); plt.close(fig)

montage(tiers["hard_mined"], "df2_audit_hard_mined.png", "DINOv2-mined hard negatives")
montage(tiers["hard_official"], "df2_audit_hard_official.png", "Official lookalikes (same pair_id, other style)")
sel.drop(columns=["bbox"]).to_csv("df2_pilot_items.csv", index=False)
print("\nsaved: df2_pilot_results.json, df2_pilot_hist.png, df2_audit_hard_mined.png, df2_audit_hard_official.png, df2_pilot_items.csv")
