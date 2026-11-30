# Cross-Domain Image Retrieval Using Pretrained Vision Models

**University of Michigan | DATASCI 507 | Fall 2026**

**Project Status:** In Progress

## Overview

This project investigates whether pretrained vision models can distinguish exact products from visually similar lookalikes in cross-domain image retrieval.

Using the DeepFashion2 dataset, the study focuses on consumer-to-shop product matching, where differences in lighting, background, viewpoint, and product appearance make accurate image retrieval challenging.

Rather than training new models, this project develops a controlled evaluation framework to assess the effectiveness and limitations of pretrained vision encoders.

## Research Objectives

- Develop a Python-based image retrieval and evaluation pipeline.
- Evaluate the ability of pretrained vision models to distinguish exact products from visually similar alternatives.
- Investigate model performance across different levels of negative-pair difficulty.
- Examine retrieval robustness under viewpoint and appearance variations.
- Identify model limitations through systematic error analysis.

## Dataset

This project uses the DeepFashion2 validation dataset, which contains consumer and commercial clothing images with detailed annotations.

- 32,153 validation annotations
- 300 products selected for preliminary experiments
- 463 consumer query images
- 1,094 commercial gallery items
- 881 positive image pairs

Product annotations, bounding boxes, and product identifiers are used to construct a controlled evaluation dataset.

## Methodology

### 1. Data Preprocessing

- Parse image annotations and product identifiers.
- Extract product regions using bounding-box annotations.
- Construct consumer-to-shop image pairs.
- Organize negative pairs according to visual similarity and difficulty.

### 2. Feature Extraction

Extract high-dimensional image embeddings using pretrained vision encoders.

Models included in the evaluation framework:

- CLIP (ViT-B/32)
- FashionSigLIP (planned)
- MODA-Fashion-CrossDomain (planned)

DINOv2 is used for hard-negative mining to identify visually similar but non-matching products.

### 3. Hard Negative Mining

Negative image pairs are categorized into four difficulty levels:

| Category | Description |
|---|---|
| Easy | Visually distinct products |
| Medium | More similar non-matching products |
| Hard – Official | Challenging lookalikes identified using dataset annotations |
| Hard – Mined | Visually similar non-matching products identified using DINOv2 embeddings |

### 4. Model Evaluation

Image similarity is computed using cosine similarity between extracted embeddings.

The evaluation framework considers two tasks:

**Product Verification**

- ROC-AUC
- Accuracy
- Precision
- Recall
- F1-score

**Image Retrieval**

- Recall@1
- Recall@5
- Recall@10

Additional analyses examine performance across negative-pair difficulty levels and viewpoint variations.

## Preliminary Results

Initial experiments were conducted using CLIP ViT-B/32 on a subset of 300 products.

### Product Verification

| Negative Difficulty | ROC-AUC |
|---|---:|
| Easy | 0.794 |
| Medium | 0.707 |
| Hard – Official | 0.573 |
| Hard – Mined | 0.538 |

The preliminary results indicate that model discrimination performance decreases substantially as negative pairs become more visually similar.

### Image Retrieval

| Metric | CLIP Performance |
|---|---:|
| Recall@1 | 12.1% |
| Recall@5 | 24.2% |
| Recall@10 | 30.2% |

These results suggest that exact-product retrieval remains challenging when products exhibit substantial visual similarity or cross-domain appearance differences.

All reported results are preliminary and based on a single pilot experiment. They should not be interpreted as final benchmark results.

## Technical Stack

- **Programming:** Python
- **Deep Learning:** PyTorch
- **Computer Vision:** CLIP, DINOv2
- **Data Processing:** NumPy, Pandas
- **Model Evaluation:** Scikit-learn
- **Visualization:** Matplotlib
- **Development:** Jupyter Notebook, Git, GitHub

## Future Work

- Complete the comparison of general-purpose and fashion-specific vision encoders.
- Expand the evaluation beyond the preliminary product subset.
- Conduct systematic robustness and error analyses.
- Investigate the impact of viewpoint changes on retrieval performance.
- Examine potential dataset overlap when evaluating fashion-specific pretrained models.

## Author

Ting-Yu Chang

M.S. in Applied Statistics

University of Michigan, Ann Arbor

Developed as part of the DATASCI 507 graduate course.
