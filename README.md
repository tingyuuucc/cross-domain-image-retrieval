# Can fashion foundation models tell the exact product from a visually similar lookalike?

**Report (PDF):** [report/Final Project.pdf](report/Final%20Project.pdf)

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
A manual audit of 100 hard negatives is in `results/audit_100.csv` (the author) and `results/audit_100_annotator2.csv` (a second annotator who did not see the author's labels).
`audit_100.csv` has the columns `tier`, the query and negative crop ids, their `pair_id_style` products, and `same_product_by_eye (1/0/unsure)`, where 1 = same product, 0 = different product, unsure = unsure.
`audit_100_annotator2.csv` is a blind sheet with only `audit_id` and the same label column (no tier or product ids); rows match by `audit_id`.
Summarise it with `python src/df2_audit_summary.py --csv results/audit_100.csv`. The result:
1 pair judged the same product, 94 different, 5 unsure (same-product rate 1.0%, Wilson 95% interval 0.2-5.4%).
The second annotator judged 0 pairs the same, 95 different, 5 unsure. The two annotators agree on 97 of 100 labels
(Cohen's kappa 0.71 over three classes); compute it with `python src/df2_audit_agreement.py --a results/audit_100.csv --b results/audit_100_annotator2.csv`.

Robustness (`src/df2_robust.py`, `results/results_robust*.csv`): on the 1,094 queries that have all four tiers, each model's
hardest tier is unchanged (CLIP: hard-mined, 0.484; FashionSigLIP and MODA: hard-official, 0.654 and 0.831). Resampling `pair_id`s
(454 of the 455 test `pair_id`s have eligible queries) gives AUC half-widths of at most 0.03, and the paired model differences
(MODA - FashionSigLIP, FashionSigLIP - CLIP) have 95% intervals that exclude zero in every tier.

![ROC-AUC by negative tier](figures/fig_auc_by_tier_cluster.png)

![Cosine similarity densities](figures/fig_score_hist.png)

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
  df2_c2s_counts.py   count consumer-to-shop positive and hard-official pairs (pair counts used in the report)
  df2_embed.py        split by pair_id, crop every item, embed with CLIP / FashionSigLIP / MODA / DINOv2
  df2_eval.py         build the negative tiers, run verification + retrieval, make figures, audit sample
  df2_examples.py     qualitative figure: exact match vs lookalike with each model's rank
  df2_audit_summary.py  count same / different / unsure in the manual audit, with Wilson intervals
  df2_audit_agreement.py  blind label sheet for a second annotator; agreement and Cohen's kappa between two annotators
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

Tested with Python 3.12 on macOS (Apple GPU via `mps`), torch 2.15.0, torchvision 0.29.2, transformers 5.24.0, open_clip 4.2.2.

```bash
pip install -r requirements.txt

# 1. annotations -> df2_items.csv (one row per clothing item)
DF2_ANNO_DIR=/path/to/validation/annos python src/df2_stats.py

# 2. (optional) count consumer-to-shop positive and hard-official pairs
python src/df2_c2s_counts.py

# 3. split, crop, embed (long step; resumable)
python src/df2_embed.py --items df2_items.csv --zip /path/to/validation
#    quick smoke test in a separate folder, so it cannot overwrite the real run:
#    python src/df2_embed.py --items df2_items.csv --zip /path/to/validation --max_pairs 30 --out smoke_out
#    python src/df2_eval.py --out smoke_out

# 4. evaluation, figures, audit sample (writes into eval_out/)
python src/df2_eval.py --out eval_out

# 5. qualitative example figure
python src/df2_examples.py --out eval_out

# 6. sensitivity check: pad crops to a square before the models' own preprocessing
python src/df2_embed.py --items df2_items.csv --zip /path/to/validation --pad --models clip,fashionsiglip,moda
python src/df2_eval.py --out eval_out --suffix _pad
python src/df2_compare_pad.py --dir eval_out      # needs both the main run and the _pad run above

# 7. robustness: common-query AUCs and cluster bootstrap by pair_id (same pairs as the main run)
python src/df2_robust.py --out eval_out           # results_robust.csv, results_robust_diff.csv, fig_auc_by_tier_cluster.png

# 8. summarise the manual audit: the author's completed labels are in results/audit_100.csv
python src/df2_audit_summary.py --csv results/audit_100.csv
# (to label your own sample, fill in eval_out/audit_100.csv and pass that path instead)
python src/df2_audit_agreement.py --a results/audit_100.csv --b results/audit_100_annotator2.csv
```

If the data are in a password-protected zip, pass `--zip /path/validation.zip` and enter the password when asked
(or use `--password`); the password is never stored. Model weights are downloaded from the Hugging Face Hub on first use:
`openai/clip-vit-base-patch32`, `Marqo/marqo-fashionSigLIP`, `HopitAI/moda-fashion-crossdomain`, `facebook/dinov2-small`.

## Limitations

- "Same product" means the same `pair_id` and `style` in the DeepFashion2 annotations. Different styles are mostly different colourways or prints of one design.
- The manual audit covers 100 hard-negative pairs (50 per hard tier) and involves two independent annotators, with three disagreements and five unsure cases per annotator. It covers only the two hard tiers.
- Each query contributes one positive and one negative per tier from a single fixed seed, which was not repeated.
- `df2_eval.py` bootstrap intervals resample single pairs (300 resamples for verification AUC, 1,000 queries for Recall@K) and may be too narrow, because items of one `pair_id` are correlated. `df2_robust.py` resamples `pair_id`s (1,000 resamples, percentile intervals); the report's Fig. 2 uses these. The Recall@K intervals were not recomputed by `pair_id`.
- An earlier CLIP pilot on 300 random products (`pilot/`) shares 52 of its 286 `pair_id`s with the test split. No model was trained, but the tier design followed that pilot.
- `figures/` holds only statistical plots; example figures that show DeepFashion2 photos are not included because the data are not redistributable.
- The models' own preprocessing resizes and centre-crops, which can cut off tall garments. The `--pad` option is a sensitivity check for this.
- Possible training-data overlap for MODA (see above).

## AI assistance

The Python scripts were drafted and debugged with AI assistants (Claude, and ChatGPT for early topic scoping) and were run, checked and adjusted by the author.
Every number in `results/` comes from running these scripts on the DeepFashion2 validation split.
