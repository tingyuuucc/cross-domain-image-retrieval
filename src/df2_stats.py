# DeepFashion2 annotation check: can we build exact-product positive pairs?
# Paste into ONE Jupyter cell (or save as a .py file) and run. Needs only pandas.
import glob, itertools, json, os, time
import pandas as pd

ANNO_DIR = os.environ.get("DF2_ANNO_DIR", "validation/annos")   # folder with the DeepFashion2 validation *.json annotation files
MAX_FILES = None      # set e.g. 2000 for a quick test run; None = read everything
PRINT_EVERY = 1000    # progress message every N files

# ---------- read every annotation file into one table (one row per item) ----------
t0 = time.time()
print("listing files ...", flush=True)
files = sorted(glob.glob(os.path.join(ANNO_DIR, "*.json")))
print(f"found {len(files)} files in {time.time() - t0:.1f}s", flush=True)
if MAX_FILES:
    files = files[:MAX_FILES]

rows, bad = [], []
for n, f in enumerate(files):
    if n % PRINT_EVERY == 0:
        print(f"  read {n}/{len(files)} files, {time.time() - t0:.0f}s elapsed", flush=True)
    try:
        with open(f) as fh:
            d = json.load(fh)
    except Exception:          # empty / truncated file (e.g. an interrupted copy or unzip)
        bad.append(f)
        continue
    image_id = os.path.splitext(os.path.basename(f))[0]
    for k, it in d.items():
        if not k.startswith("item"):
            continue
        rows.append(dict(
            image_id=image_id, source=d["source"], pair_id=d["pair_id"],
            style=it["style"], category_id=it["category_id"], category_name=it["category_name"],
            bbox=it["bounding_box"], viewpoint=it.get("viewpoint"), occlusion=it.get("occlusion"),
            zoom_in=it.get("zoom_in"), scale=it.get("scale"),
        ))
print(f"done reading in {time.time() - t0:.0f}s", flush=True)
print(f"unreadable files skipped: {len(bad)}", bad[:5], "\n", flush=True)
items = pd.DataFrame(rows)
items.to_csv("df2_items.csv", index=False)

print(f"annotation files: {len(files)}   items: {len(items)}")
print("\nimages by source (shop = store photo, user = consumer photo):")
print(items.drop_duplicates("image_id")["source"].value_counts())
print("\nitems with style > 0 (can form a pair):", int((items["style"] > 0).sum()),
      "| style == 0 (cannot):", int((items["style"] == 0).sum()))

# ---------- positive pairs: same pair_id AND same style (> 0), one shop item + one consumer item ----------
paired = items[items["style"] > 0].copy()
n_by_src = paired.groupby(["pair_id", "style"])["source"].value_counts().unstack(fill_value=0)
for c in ["shop", "user"]:
    if c not in n_by_src:
        n_by_src[c] = 0
n_by_src["pos_pairs"] = n_by_src["shop"] * n_by_src["user"]
usable = n_by_src[n_by_src["pos_pairs"] > 0]
print(f"\nproducts (pair_id, style > 0): {len(n_by_src)}")
print(f"products with BOTH shop and consumer items: {len(usable)}")
print(f"consumer-shop positive item pairs: {int(usable['pos_pairs'].sum())}")
print("\nshop items per usable product:\n", usable["shop"].describe().round(2))
print("\nconsumer items per usable product:\n", usable["user"].describe().round(2))

print("\nitems per category:\n", items["category_name"].value_counts())
print("\nviewpoint (1 = no wear, 2 = frontal, 3 = side or back):\n", items["viewpoint"].value_counts().sort_index())

# ---------- official lookalikes: same pair_id, DIFFERENT style, same category (shop items) ----------
shop = paired[paired["source"] == "shop"]
styles_per_pair = shop.groupby("pair_id")["style"].nunique()
multi = styles_per_pair[styles_per_pair >= 2].index
n_hard = 0
for _, g in shop[shop["pair_id"].isin(multi)].groupby("pair_id"):
    for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
        if a["style"] != b["style"] and a["category_id"] == b["category_id"]:
            n_hard += 1
print(f"\npair_ids with >= 2 different styles among shop items: {len(multi)} of {len(styles_per_pair)}")
print(f"shop-item pairs: same pair_id, different style, same category (official hard negatives): {n_hard}")
print("\nsaved: df2_items.csv  (one row per item, includes bbox for cropping)")
