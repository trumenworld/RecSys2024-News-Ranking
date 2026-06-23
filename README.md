# RecSys 2024 News CTR Ranking

This repository contains a local reproduction and extension of the RecSys 2024 EB-NeRD news recommendation task. The goal is to rank candidate news articles inside each user impression and optimize ranking metrics such as avgAUC, MRR, NDCG@5, and NDCG@10.

The project starts from the official FuxiCTR DIN baseline, then builds a stronger candidate-level ranking pipeline with CatBoostRanker feature engineering, a candidate-set Transformer reranker, and z-score blending.

## Highlights

- Reproduced the FuxiCTR DIN baseline for EB-NeRD click-through rate prediction.
- Converted impression logs into candidate-level ranking samples.
- Built CatBoostRanker features for freshness, in-view trend, rolling trend, user trend, history interest, candidate position, and in-impression rank/ratio signals.
- Implemented a candidate-set Transformer that models interactions among candidates in the same impression.
- Added model blending utilities with z-score, raw-score, and rank-based prediction normalization.
- Organized local benchmark reports and interview-oriented project notes.

## Local Best Result

The best local validation result was obtained on a sampled EB-NeRD large validation split:

```text
Train impressions: 50,000
Valid impressions: 10,000
Valid candidate rows: 112,096

AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

The primary metrics are avgAUC, MRR, and NDCG@10 because the task is an impression-level ranking problem rather than a plain binary classification problem.

## Repository Structure

```text
config/                         Model and training configs
data/                           Data preparation scripts only; raw data is not committed
docs/                           Project reading notes and technical summaries
reports/                        Local benchmark and feature-engineering reports
src/DIN.py                      FuxiCTR DIN baseline model
tools/build_catboost_dataset.py CatBoost feature engineering pipeline
tools/train_catboost_ranker.py  CatBoostRanker training and metrics
tools/train_transformer_ranker.py Candidate-set Transformer reranker
tools/blend_catboost_predictions.py Prediction blending utilities
```

## Main Pipeline

```text
EB-NeRD behaviors/history/articles
  -> explode article_ids_inview into candidate-level rows
  -> build click labels from article_ids_clicked
  -> join article, user, time, history, and trend features
  -> train CatBoostRanker with impression_id as group_id
  -> train candidate-set Transformer on the same ranking dataset
  -> blend CatBoost and Transformer predictions
  -> evaluate avgAUC, MRR, NDCG@5, and NDCG@10
```

## Models

### DIN Baseline

The DIN model is based on FuxiCTR. It uses target-aware attention between the current candidate article and the user's historical clicked article sequence.

Key files:

- `src/DIN.py`
- `data/prepare_data_demo.py`
- `data/prepare_data_v1.py`
- `config/DIN_ebnerd_demo_x1_tuner_config_01.yaml`
- `config/DIN_ebnerd_large_x1_tuner_config_01.yaml`

### CatBoostRanker

CatBoostRanker is trained with `impression_id` as the query group, which better matches the competition's group-wise ranking metrics.

Important feature groups include:

- Article freshness and popularity
- In-view trend features
- Rolling trend features
- User trend features
- Candidate position features
- User history interest features
- In-impression rank and ratio features
- Log-transformed skewed count features

### Candidate-Set Transformer

The Transformer reranker takes all candidates in the same impression as one sequence. This allows self-attention to model candidate-to-candidate interactions and listwise ranking behavior.

It uses:

- Numeric feature projection
- Categorical feature embeddings
- Learnable position embeddings
- Transformer encoder layers
- Listwise loss plus auxiliary BCE loss

## Data Notice

Raw EB-NeRD data, generated parquet datasets, model checkpoints, prediction files, and local dependency folders are intentionally excluded from this repository because they are large and may be subject to dataset redistribution rules.

To reproduce the experiments, download the EB-NeRD dataset from the official RecSys 2024 Challenge source and place it under the expected `data/` directory.

## Environment

```bash
pip install -r requirements.txt
```

The original DIN baseline uses FuxiCTR. CatBoost and PyTorch are used for the ranking and Transformer experiments.

## Example Commands

Prepare demo data:

```bash
python data/prepare_data_demo.py
```

Train DIN baseline:

```bash
python run_param_tuner.py --config config/DIN_ebnerd_demo_x1_tuner_config_01.yaml --gpu -1
```

Build a CatBoost ranking dataset:

```bash
python tools/build_catboost_dataset.py --help
```

Train CatBoostRanker:

```bash
python tools/train_catboost_ranker.py --help
```

Train candidate-set Transformer:

```bash
python tools/train_transformer_ranker.py --help
```

Blend predictions:

```bash
python tools/blend_catboost_predictions.py --help
```

## Acknowledgements

This project is based on the RecSys 2024 Challenge and the FuxiCTR/RecZoo baseline code. The extended CatBoost feature engineering, Transformer reranking, local benchmark organization, and blending experiments were added for project reproduction and study.
