# Pilot on arturayupov/womens-fashion-catalog  (run in Google Colab, GPU optional)
# Setup cell:  !pip install -q datasets transformers pillow matplotlib scikit-learn requests
#
# NOT TESTED by Claude: the sandbox could not reach Hugging Face.
# Column names below follow the dataset page (images: product_id, image_url, image_index;
# products: id, category / product_type). Read the printed column lists first; if a name
# differs, change it in the CONFIG block.

import io, itertools, json, random, time
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

# ---------------- CONFIG ----------------
REPO = "arturayupov/womens-fashion-catalog"
SEED, N_PRODUCTS, MAX_IMGS = 0, 300, 3     # pilot size
IMG_PID, IMG_URL, IMG_ORDER = "product_id", "image_url", "image_index"
PROD_ID = "id"
random.seed(SEED); np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- 1. load tables ----------------
images = load_dataset(REPO, "images", split="train").to_pandas()
products = load_dataset(REPO, "products", split="train").to_pandas()
print("images columns:", images.columns.tolist())
print("products columns:", products.columns.tolist())

cat_col = "category" if "category" in products.columns else "product_type"
images["pid"] = images[IMG_PID].astype(str)
products["pid"] = products[PROD_ID].astype(str)
images = images.merge(products[["pid", cat_col]].rename(columns={cat_col: "cat"}), on="pid", how="left")
images["cat"] = images["cat"].fillna("unknown").astype(str)

# ---------------- 2. data understanding numbers (for the proposal) ----------------
per_prod = images.groupby("pid").size()
print(f"\nproducts with images: {len(per_prod)}   image rows: {len(images)}")
print("images per product:\n", per_prod.describe().round(2))
print("products with >=2 images:", int((per_prod >= 2).sum()))
print("top categories:\n", images.drop_duplicates("pid")["cat"].value_counts().head(10))

# ---------------- 3. sample products, download images ----------------
eligible = per_prod[per_prod >= 2].index.to_numpy()
chosen = np.random.choice(eligible, size=min(int(N_PRODUCTS * 1.3), len(eligible)), replace=False)
sub = (images[images["pid"].isin(chosen)]
       .sort_values(["pid", IMG_ORDER] if IMG_ORDER in images.columns else ["pid"])
       .groupby("pid").head(MAX_IMGS).reset_index(drop=True))

def fetch(url):
    try:
        r = requests.get(url, timeout=15); r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB"); im.thumbnail((448, 448))
        return im
    except Exception:
        return None

t0 = time.time()
with ThreadPoolExecutor(16) as ex:
    sub["img"] = list(ex.map(fetch, sub[IMG_URL]))
print(f"\ndownload: {time.time() - t0:.0f}s, failed {sub['img'].isna().sum()} of {len(sub)}")
sub = sub.dropna(subset=["img"])
keep = sub.groupby("pid").size(); keep = keep[keep >= 2].index[:N_PRODUCTS]
df = sub[sub["pid"].isin(keep)].reset_index(drop=True)
print(f"final pilot set: {df['pid'].nunique()} products, {len(df)} images")

# ---------------- 4. embeddings ----------------
@torch.no_grad()
def embed(fn, ims, bs=64):
    out = []
    for i in range(0, len(ims), bs):
        out.append(torch.nn.functional.normalize(fn(ims[i:i + bs]), dim=-1).cpu())
    return torch.cat(out).numpy()

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
# Newer transformers versions return an output object from get_image_features(),
# so build the projected CLIP image embedding explicitly (works across versions).
def clip_fn(b):
    px = cproc(images=b, return_tensors="pt")["pixel_values"].to(device)
    return clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)

dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino_fn = lambda b: dino(**dproc(images=b, return_tensors="pt").to(device)).pooler_output

ims = df["img"].tolist()
t0 = time.time(); Zc = embed(clip_fn, ims); t_clip = time.time() - t0
t0 = time.time(); Zd = embed(dino_fn, ims); t_dino = time.time() - t0
print(f"\ndevice={device}  CLIP: {1000 * t_clip / len(ims):.1f}s/1000 imgs   DINOv2-small: {1000 * t_dino / len(ims):.1f}s/1000 imgs")
if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

# ---------------- 5. pairs ----------------
pid, cat = df["pid"].to_numpy(), df["cat"].to_numpy()
Sd = Zd @ Zd.T
pos = [(i, j) for _, g in df.groupby("pid") for i, j in itertools.combinations(g.index, 2)]
pairs = {"positive": [], "easy": [], "medium": [], "hard": []}
for i, j in pos:
    same_cat = np.where((cat == cat[i]) & (pid != pid[i]))[0]
    diff_cat = np.where(cat != cat[i])[0]
    if len(same_cat) == 0:
        continue
    pairs["positive"].append((i, j))
    pairs["medium"].append((i, int(random.choice(same_cat))))
    pairs["hard"].append((i, int(same_cat[np.argmax(Sd[i, same_cat])])))   # mined with DINOv2, scored with CLIP
    if len(diff_cat):
        pairs["easy"].append((i, int(random.choice(diff_cat))))

score = {k: np.array([Zc[a] @ Zc[b] for a, b in v]) for k, v in pairs.items()}
print("\npair counts:", {k: len(v) for k, v in pairs.items()})

# ---------------- 6. verification AUC per tier ----------------
res = {}
for tier in ["easy", "medium", "hard"]:
    if len(score[tier]) == 0:
        continue
    y = np.r_[np.ones(len(score["positive"])), np.zeros(len(score[tier]))]
    s = np.r_[score["positive"], score[tier]]
    res[f"auc_{tier}"] = float(roc_auc_score(y, s))
print("ROC-AUC (CLIP ViT-B/32), positive vs:", {k: round(v, 3) for k, v in res.items()})

# ---------------- 7. retrieval Recall@K over all pilot images ----------------
S = Zc @ Zc.T
np.fill_diagonal(S, -np.inf)
order = np.argsort(-S, axis=1)[:, :5]
hit = pid[order] == pid[:, None]
res["recall@1"], res["recall@5"] = float(hit[:, 0].mean()), float(hit.any(1).mean())
print(f"Recall@1 = {res['recall@1']:.3f}   Recall@5 = {res['recall@5']:.3f}   (gallery = {len(df)} images)")

# ---------------- 8. outputs ----------------
res.update(n_products=int(df["pid"].nunique()), n_images=len(df), device=device,
           sec_per_1000_clip=1000 * t_clip / len(ims), sec_per_1000_dino=1000 * t_dino / len(ims))
json.dump(res, open("pilot_results.json", "w"), indent=2)

plt.figure(figsize=(6, 3.5))
for k in ["positive", "easy", "medium", "hard"]:
    if len(score[k]):
        plt.hist(score[k], bins=40, alpha=.5, label=k, density=True)
plt.xlabel("CLIP cosine similarity"); plt.ylabel("density"); plt.legend()
plt.title("Same-product vs. different-product pairs (pilot)")
plt.savefig("pilot_similarity_hist.png", dpi=150, bbox_inches="tight")

# 100 hard pairs to inspect by eye (are they really different products?)
audit = pd.DataFrame([{"url_a": df[IMG_URL][a], "url_b": df[IMG_URL][b], "pid_a": pid[a], "pid_b": pid[b]}
                      for a, b in pairs["hard"][:100]])
audit.to_csv("hard_pairs_to_audit.csv", index=False)
print("\nsaved: pilot_results.json, pilot_similarity_hist.png, hard_pairs_to_audit.csv")
