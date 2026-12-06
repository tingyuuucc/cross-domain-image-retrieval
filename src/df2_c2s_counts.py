"""Count consumer-to-shop pairs in the DeepFashion2 validation split.

Reads df2_items.csv (made by df2_stats.py) and counts, for CONSUMER query items:
  - positive pairs      : consumer item vs shop item, same pair_id and same style (> 0)
  - hard-official pairs : consumer item vs shop item, same pair_id, DIFFERENT style (both > 0), same category
Run from the folder that contains df2_items.csv.
"""
import pandas as pd

ITEMS_CSV = "df2_items.csv"

items = pd.read_csv(ITEMS_CSV)
items = items[items["style"] > 0].copy()          # style 0 cannot form a pair
cons = items[items["source"] == "user"]
shop = items[items["source"] == "shop"]
print("consumer items (style>0):", len(cons), "| shop items (style>0):", len(shop))

# number of shop items per product, and per (pair_id, category)
shop_prod = shop.groupby(["pair_id", "style"]).size().rename("n_same_prod")
shop_cat = shop.groupby(["pair_id", "category_id"]).size().rename("n_pair_cat")
shop_prod_cat = shop.groupby(["pair_id", "style", "category_id"]).size().rename("n_same_prod_cat")

c = cons.join(shop_prod, on=["pair_id", "style"]).join(shop_cat, on=["pair_id", "category_id"]) \
        .join(shop_prod_cat, on=["pair_id", "style", "category_id"])
c[["n_same_prod", "n_pair_cat", "n_same_prod_cat"]] = c[["n_same_prod", "n_pair_cat", "n_same_prod_cat"]].fillna(0).astype(int)

# positives: all shop items of the same product (same pair_id and style)
n_pos = int(c["n_same_prod"].sum())
# hard-official: shop items with same pair_id and category but a different style
c["n_hard_official"] = c["n_pair_cat"] - c["n_same_prod_cat"]
n_hard = int(c["n_hard_official"].sum())

usable = c[c["n_same_prod"] > 0]        # consumer queries whose product also has a shop item
print(f"\nconsumer-to-shop positive pairs                    : {n_pos}   (should match Table 1: 69,813)")
print(f"consumer-to-shop hard-official negative pairs (all consumer items)    : {n_hard}")
print(f"consumer-to-shop hard-official negative pairs (usable queries only)   : {int(usable['n_hard_official'].sum())}")
print(f"usable consumer queries                            : {len(usable)}")
print(f"usable queries with >= 1 hard-official negative    : {int((usable['n_hard_official'] > 0).sum())}")
