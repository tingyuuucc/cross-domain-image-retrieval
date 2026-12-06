# Can fashion foundation models tell the exact product from a visually similar lookalike?

DATASCI 507 final project (University of Michigan). A controlled evaluation of three pretrained image encoders on
DeepFashion2 consumer-to-shop **pair verification** and **retrieval**: CLIP ViT-B/32, Marqo-FashionSigLIP and
MODA-Fashion-CrossDomain. DINOv2 (small) is used only to mine hard negatives and is never scored.
No model is trained or fine-tuned here; the project compares existing models.

## Headline results (test split, DeepFashion2 validation annotations)

Verification, ROC-AUC against each negative tier (positives: same `pair_id` and same `style`):

| Model | easy | medium | hard-official | hard-mined |
|---|---|---|---|---|
| CLIP ViT-B/32 | 0.776 | 0.718 | 0.545 | 0.465 |
| Marqo-FashionSigLIP | 0.978 | 0.934 | 0.654 | 0.824 |
| MODA-Fashion-CrossDomain | 0.996 | 0.985 | 0.831 | 0.955 |

Retrieval (consumer query to 4,734 shop items; 2,216 queries):

| Model | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| CLIP ViT-B/32 | 0.127 | 0.228 | 0.285 | 0.183 |
| Marqo-FashionSigLIP | 0.665 | 0.819 | 0.866 | 0.737 |
| MODA-Fashion-CrossDomain | 0.847 | 0.924 | 0.952 | 0.882 |

`hard-official` negatives (same `pair_id`, different `style`, same category) cover 1,094 test queries.
Full tables with confidence intervals, thresholds and viewpoint breakdowns are in `results/`.
A manual audit of 100 hard negatives (single annotator) is in `results/audit_100.csv`:
1 pair judged the same product, 94 different, 5 unsure (same-product rate 1.0%, Wilson 95% interval 0.2-5.4%).

Sensitivity check (`--pad`, crops padded to a gray square): FashionSigLIP and MODA AUCs change by at most 0.005 and the
model order is unchanged in every tier; CLIP improves on easy (0.776 to 0.813) and hard-mined (0.465 to 0.504).
See `results/compare_pad_verification.csv` and `results/compare_pad_retrieval.csv`.

**Caution when reading the MODA numbers.** MODA was fine-tuned on DeepFashion2 consumer-shop pairs by its authors and the
split used for training is not documented, so the evaluation images may overlap with its training data. MODA results are
reported next to the other models but should not be read as evidence that its training caused any difference.

## Negative tiers

| Tier | Definition (consumer query vs shop item) |
|---|---|
| easy | different category |
| medium | same category, different `pair_id`, random |
| hard-official | same `pair_id`, different `style` (both > 0), same category |
| hard-mined | same category, different `pair_id`, nearest neighbour under DINOv2 |

Splits are made at the `pair_id` level (60/20/20, seed 0). The validation split chooses one cosine threshold per model;
the test split is used for reporting. Only val and test items are embedded because nothing is trained.

## Repository layout

```
src/
  df2_stats.py        read the annotation JSON files, write df2_items.csv, print dataset statistics
  df2_c2s_counts.py   count consumer-to-shop positive and hard-official pairs (Table I numbers)
  df2_embed.py        split by pair_id, crop every item, embed with CLIP / FashionSigLIP / MODA / DINOv2
  df2_eval.py         build the negative tiers, run verification + retrieval, make figures, audit sample
  df2_examples.py     qualitative figure: exact match vs lookalike with each model's rank
  df2_audit_summary.py  count same / different / unsure in the manual audit, with Wilson intervals
  df2_compare_pad.py    compare the main run with the --pad sensitivity run
  df2_robust.py         common-query AUCs and cluster bootstrap by pair_id (reads eval_pairs.csv, same pairs)
pilot/                small pilot scripts used to design the study (not needed to reproduce the final results)
results/              CSV/JSON outputs of the final run, manual audit labels
figures/              figures used in the report
```

## Data

DeepFashion2 is not redistributed here. Request access through the official repository
(https://github.com/switchablenorms/DeepFashion2) and download the **validation** split (`image/` and `annos/`).
Images and derived crops/embeddings are excluded from this repository.

## Reproduce

Tested with Python 3.12 on macOS (Apple GPU via `mps`), torch 2.15.0, transformers 5.24.0, open_clip 4.2.2.

```bash
pip install -r requirements.txt

# 1. annotations -> df2_items.csv (one row per clothing item)
DF2_ANNO_DIR=/path/to/validation/annos python src/df2_stats.py

# 2. (optional) Table I counts for consumer-to-shop pairs
python src/df2_c2s_counts.py

# 3. split, crop, embed (long step; resumable). Add --max_pairs 30 for a quick smoke test.
python src/df2_embed.py --items df2_items.csv --zip /path/to/validation

# 4. evaluation, figures, audit sample (writes into eval_out/)
python src/df2_eval.py --out eval_out

# 5. qualitative example figure
python src/df2_examples.py --out eval_out

# 6. summarise the manual audit (after labelling eval_out/audit_100.csv) and compare with the --pad run
python src/df2_audit_summary.py --csv eval_out/audit_100.csv
python src/df2_compare_pad.py --dir eval_out
python src/df2_robust.py --out eval_out        # results_robust.csv, results_robust_diff.csv

# sensitivity check: pad crops to a square before the models' own preprocessing
python src/df2_embed.py --items df2_items.csv --zip /path/to/validation --pad --models clip,fashionsiglip,moda
python src/df2_eval.py --out eval_out --suffix _pad
```

If the data are in a password-protected zip, pass `--zip /path/validation.zip` and enter the password when asked
(or use `--password`); the password is never stored. Model weights are downloaded from the Hugging Face Hub on first use:
`openai/clip-vit-base-patch32`, `Marqo/marqo-fashionSigLIP`, `HopitAI/moda-fashion-crossdomain`, `facebook/dinov2-small`.

## Limitations

- "Same product" means the same `pair_id` and `style` in the DeepFashion2 annotations. Different styles are mostly different colourways or prints of one design.
- The manual audit has one annotator and 50 pairs per hard tier, and covers only the two hard tiers.
- Each query contributes one positive and one negative per tier (fixed seed), and bootstrap intervals resample pairs, not `pair_id`s.
- `figures/` holds only statistical plots; example figures that show DeepFashion2 photos are not included because the data are not redistributable.
- The models' own preprocessing resizes and centre-crops, which can cut off tall garments. The `--pad` option is a sensitivity check for this.
- Possible training-data overlap for MODA (see above).

## AI assistance

The Python scripts were drafted and debugged with AI assistants (Claude, and ChatGPT for early topic scoping) and were run, checked and adjusted by the author.
Every number in `results/` comes from running these scripts on the DeepFashion2 validation split.
