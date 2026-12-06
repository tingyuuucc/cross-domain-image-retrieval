# Step 1 of 2: split by pair_id, crop every needed item once, embed with CLIP / FashionSigLIP / MODA / DINOv2.
# Run from the folder that holds df2_items.csv:   python df2_embed.py
# Needs: pip install torch torchvision transformers open_clip_torch pillow pandas numpy
#
# Outputs (in OUT_DIR):  items_eval.csv, crops/<row>.jpg, emb_clip.npy, emb_fashionsiglip.npy,
#                        emb_moda.npy, emb_dinov2.npy   (row i of every .npy = row i of items_eval.csv)
# Resumable: crops and finished embedding files are skipped on a re-run.
# Only the val + test pair_ids are embedded (the train split is not used because nothing is trained).
#
# NOT TESTED by Claude against the real model weights (no network / GPU in the sandbox);
# the split + crop logic was tested on a synthetic zip with --stub.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Mac/Anaconda OpenMP fix, same as the pilot
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse, ast, getpass, io, time, zipfile
import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="df2_items.csv")
ap.add_argument("--zip", default="validation", help="path to validation.zip or to the extracted validation folder (contains image/ and annos/)")
ap.add_argument("--out", default="eval_out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_pairs", type=int, default=0, help="debug: keep only this many pair_ids per split (0 = all)")
ap.add_argument("--models", default="clip,fashionsiglip,moda,dinov2")
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--pad", action="store_true", help="sensitivity check: pad each crop to a square (gray) before the model preprocessing, so the centre crop does not cut off tall garments; outputs emb_<model>_pad.npy")
ap.add_argument("--stub", action="store_true", help="test mode: random embeddings, no model download")
ap.add_argument("--password", default=None, help="zip password (otherwise asked, not stored)")
args = ap.parse_args()
os.makedirs(f"{args.out}/crops", exist_ok=True)

# ---------------- 1. split by pair_id (60/20/20) ----------------
items = pd.read_csv(args.items, dtype={"image_id": str})
items["bbox"] = items["bbox"].apply(ast.literal_eval)
items = items[items["style"] > 0].reset_index(drop=True)            # style 0 cannot form a pair
pids = np.array(sorted(items["pair_id"].unique()))
rng = np.random.RandomState(args.seed)
rng.shuffle(pids)
n = len(pids)
split_of = {}
for i, p in enumerate(pids):
    split_of[p] = "train" if i < 0.6 * n else ("val" if i < 0.8 * n else "test")
items["split"] = items["pair_id"].map(split_of)
print("pair_ids per split:", pd.Series(split_of).value_counts().to_dict())
items = items[items["split"].isin(["val", "test"])]
if args.max_pairs:
    keep = []
    for s in ["val", "test"]:
        keep += list(pids[[split_of[p] == s for p in pids]][: args.max_pairs])
    items = items[items["pair_id"].isin(keep)]
items = items.reset_index(drop=True)
items["prod"] = items["pair_id"].astype(str) + "_" + items["style"].astype(str)

# ---------------- 2. crop each item once and cache it ----------------
crop_path = lambda i: f"{args.out}/crops/{i}.jpg"
todo = [i for i in range(len(items)) if not os.path.exists(crop_path(i))]
if todo:
    if os.path.isdir(args.zip):                       # already-extracted folder (e.g. ~/Desktop/validation)
        stem2name = {}
        for root, _, files in os.walk(args.zip):
            for fn in files:
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    stem2name[fn.rsplit(".", 1)[0]] = os.path.join(root, fn)
        read_bytes = lambda name: open(name, "rb").read()
    else:
        pw = (args.password or getpass.getpass("zip password (not stored): ")).encode()
        zf = zipfile.ZipFile(args.zip)
        stem2name = {nm.rsplit("/", 1)[-1].rsplit(".", 1)[0]: nm for nm in zf.namelist()
                     if nm.lower().endswith((".jpg", ".jpeg", ".png"))}
        read_bytes = lambda name: zf.read(name, pwd=pw)
    print("images found:", len(stem2name), "| crops to make:", len(todo))
    t0 = time.time()
    for k, (image_id, g) in enumerate(items.loc[todo].groupby("image_id")):
        name = stem2name.get(image_id)
        if name is None:
            continue
        try:
            im = Image.open(io.BytesIO(read_bytes(name))).convert("RGB")
        except Exception as e:
            print("could not read", name, type(e).__name__, str(e)[:80]); continue
        for i, r in g.iterrows():
            x1, y1, x2, y2 = r["bbox"]
            x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(im.width, x2), min(im.height, y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                c = im.crop((x1, y1, x2, y2)); c.thumbnail((448, 448))
                c.save(crop_path(i), quality=95)
        if k % 500 == 0:
            print(f"  images processed: {k}  ({time.time() - t0:.0f}s)")
ok = np.array([os.path.exists(crop_path(i)) for i in range(len(items))])
print(f"items with a usable crop: {ok.sum()} / {len(items)}")
items = items[ok].reset_index(drop=False).rename(columns={"index": "crop_id"})   # crop_id = file name
items.drop(columns=["bbox"]).to_csv(f"{args.out}/items_eval.csv", index=False)
print(items.groupby(["split", "source"]).size().unstack())

# ---------------- 3. embeddings ----------------
if args.stub:
    torch = None; device = "stub"
else:
    import torch
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)
paths = [crop_path(c) for c in items["crop_id"]]

def build(name):
    """returns (image_fn, preprocess): preprocess maps a PIL image to a tensor, image_fn maps a batch tensor to embeddings."""
    if name == "clip":                                                    # [1, 10]
        from transformers import CLIPModel, CLIPProcessor
        m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
        p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        return (lambda x: m.visual_projection(m.vision_model(pixel_values=x).pooler_output),
                lambda im: p(images=im, return_tensors="pt")["pixel_values"][0])
    if name in ("fashionsiglip", "moda"):                                 # [8], [9] via open_clip
        import open_clip
        hub = {"fashionsiglip": "hf-hub:Marqo/marqo-fashionSigLIP",
               "moda": "hf-hub:HopitAI/moda-fashion-crossdomain"}[name]
        m, _, pre = open_clip.create_model_and_transforms(hub)
        m = m.to(device).eval()
        return (lambda x: m.encode_image(x)), pre
    if name == "dinov2":                                                  # [4], only used to mine hard negatives
        from transformers import AutoImageProcessor, AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
        p = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        return ((lambda x: m(pixel_values=x).pooler_output),
                (lambda im: p(images=im, return_tensors="pt")["pixel_values"][0]))
    raise ValueError(name)

def pad_square(im, fill=(128, 128, 128)):
    w, h = im.size
    if w == h: return im
    s_ = max(w, h); canvas = Image.new("RGB", (s_, s_), fill)
    canvas.paste(im, ((s_ - w) // 2, (s_ - h) // 2)); return canvas

class DS(torch.utils.data.Dataset if torch else object):
    def __init__(self, paths, pre): self.paths, self.pre = paths, pre if not args.pad else (lambda im, _p=pre: _p(pad_square(im)))
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.pre(Image.open(self.paths[i]).convert("RGB"))

for name in args.models.split(","):
    f = f"{args.out}/emb_{name}{'_pad' if args.pad else ''}.npy"
    if os.path.exists(f):
        print("skip (exists):", f); continue
    t0 = time.time()
    if args.stub:
        Z = np.random.RandomState(1).randn(len(paths), 32).astype("float32")
    else:
        fn, pre = build(name)
        dl = torch.utils.data.DataLoader(DS(paths, pre), batch_size=args.bs, num_workers=0)
        out = []
        with torch.no_grad():
            for b, x in enumerate(dl):
                z = torch.nn.functional.normalize(fn(x.to(device)).float(), dim=-1)
                out.append(z.cpu())
                if b % 20 == 0:
                    print(f"  {name}: {min((b + 1) * args.bs, len(paths))}/{len(paths)}  ({time.time() - t0:.0f}s)")
        Z = torch.cat(out).numpy()
    np.save(f, Z)
    print(f"saved {f}  shape={Z.shape}  {time.time() - t0:.0f}s")
print("done. next: python df2_eval.py --out", args.out)
