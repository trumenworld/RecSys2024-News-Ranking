# First-Place Solution Reproduction Notes

This file tracks the parts of the RecSys Challenge 2024 first-place solution that have been reproduced or adapted into this local project.

## Source Code Checked

Local reference repo:

```text
external/recsys-challenge-2024-1st-place-master
```

The first-place solution is not a single model. It is a three-part pipeline:

```text
kami       -> candidate generation, handcrafted features, CatBoost / third model
kfujikawa  -> Transformer-style neural models and pseudo labeling
sugawarya  -> final weighted mean / stacking / submission file
```

Our current project is closest to the `kami` CatBoost path, so the first reproduction step focused on portable feature engineering rather than the full Transformer stack.

## Reproduced Feature Ideas

Implemented in:

```text
tools/build_catboost_dataset.py
```

New flags:

```text
--with-recent-inview
--with-transition-features
--transition-full-history
--with-click-priors
--click-priors-full-history
```

### 1. Recent In-View Repetition

Reference idea:

```text
kami/features/c_is_viewed/run.py
```

Meaning:

```text
For a candidate article in the current impression, check whether the same article appeared in the user's previous 1/2/5/10/20 impressions.
```

Generated features:

```text
seen_prev_inview_1
seen_prev_inview_2
seen_prev_inview_5
seen_prev_inview_10
seen_prev_inview_20
```

These are also converted into within-impression rank/ratio context features when `--with-impression-context` is enabled.

### 2. Last-Article Transition Probability

Reference idea:

```text
kami/features/y_transition_prob_from_first/run.py
```

Meaning:

```text
Build article-to-article transition counts from user history.
For each user, take the last article in their history.
For each candidate, compute whether users historically moved from that last article to the candidate article.
```

Generated features:

```text
transition_count_from_last
transition_from_count
transition_prob_from_last
transition_has_path_from_last
```

`--transition-full-history` is closer to the first-place implementation because it builds the transition table from the full split history. It is much slower locally, so the default uses only the sampled users' history for fast experiments.

### 3. Historical Click Priors

Reference ideas:

```text
kami/features/a_click_ranking/run.py
kami/features/a_click_ratio/run.py
kami/features/a_click_ratio_multi/run.py
```

Meaning:

```text
Use user history clicks to estimate article/category/topic/entity popularity priors.
```

Generated feature families:

```text
click_article_count
click_article_user_count
click_article_ratio
click_article_rank
click_category_ratio
click_subcategory_ratio_mean/max/min/std
click_topics_ratio_mean/max/min/std
click_entity_group_ratio_mean/max/min/std
```

These features improved global AUC but did not beat v1 on MRR/NDCG when used as a single model. They were useful in a blend, which suggests they carry complementary probability/priors information rather than pure top-k ranking signal.

## Fair 20k Comparison

Both rows use:

```text
train impressions: 20,000
valid impressions: 5,000
CatBoost params: config/catboost_ranker_gpu_5000.json
loss: YetiRank
eval metric: NDCG@10
GPU: enabled
```

| Experiment | AUC | avgAUC | MRR | NDCG@5 | NDCG@10 | LogLoss diagnostic |
| --- | --- | --- | --- | --- | --- | --- |
| catboost_ranker_20k_sprint_v1_gpu_5000 | 0.842860 | 0.830888 | 0.631830 | 0.698972 | 0.716249 | 0.417572 |
| catboost_ranker_20k_firstplace_v1_gpu_5000 | 0.844258 | 0.833728 | 0.635732 | 0.703138 | 0.719986 | 0.403919 |
| catboost_ranker_20k_firstplace_v2_click_priors_gpu_5000 | 0.849632 | 0.834050 | 0.635673 | 0.702348 | 0.719929 | 0.395777 |
| blend_zscore_20k_firstplace_v1_v2_fine | 0.848530 | 0.834126 | 0.636798 | 0.703898 | 0.720941 | 0.706172 |

Delta:

```text
AUC      +0.001398
avgAUC   +0.002840
MRR      +0.003902
NDCG@5   +0.004166
NDCG@10  +0.003737
```

Interpretation:

```text
The first-place-style recent exposure and transition features give a stable small gain.
The main gain still comes from article freshness, future/past exposure trend, and within-impression relative ranking features.
Click-prior features improve global AUC and blend well with v1, but do not improve the best single-model NDCG@10.
```

## 50k Scale Check

The same click-prior feature package was also tested on the main 50k/10k local validation setup.

Single model:

```text
catboost_ranker_50k_firstplace_v2_click_priors_gpu_5000
AUC      0.855990
avgAUC   0.839099
MRR      0.647927
NDCG@5   0.713863
NDCG@10  0.730240
```

This has the highest single-model global AUC so far, but its top-k ranking metrics are below the current best 50k sprint model and top-3 blend.

I also tried adding it to the strongest 50k top-3 z-score ensemble:

```text
base weights:
sprint  0.77
user    0.12
rolling 0.11

direct search over click-prior weight:
best NDCG@10 remains at click-prior weight = 0
```

Interpretation:

```text
At 20k scale, click priors add useful complementary signal.
At 50k scale, the strongest trend/context features already cover most of that ranking information, so click priors do not improve final NDCG@10.
```

## Feature Importance Observation

In the 20k first-place-style run, the useful new signals are mostly the recent in-view features:

```text
seen_prev_inview_2_rank_desc_context
seen_prev_inview_1_rank_desc_context
seen_prev_inview_2_rank_asc_context
seen_prev_inview_1_rank_asc_context
seen_prev_inview_20_rank_desc_context
```

The transition probability features are much weaker and sparse in the current local setup. They may need:

```text
1. full-history transition statistics
2. larger training data
3. item-to-item/co-visitation variants
4. using transition outputs as ensemble features
```

In the click-prior run, the model used category/topic click priors:

```text
click_category_ratio
click_subcategory_ratio_max
click_topics_ratio_min
click_article_rank_ratio_in_impression
click_article_user_rank_ratio_in_impression
```

The interview-level explanation is:

```text
Click priors are strong global popularity signals, so they help AUC/logloss. But within one impression, the ranking winner is often decided by freshness, short-window trend, and user-specific context, so click priors are better as complementary ensemble signals.
```

## Transformer Branch

I also added a lightweight candidate-set Transformer reranker in:

```text
tools/train_transformer_ranker.py
```

It is not a full reproduction of the first-place `kfujikawa` neural pipeline, but it captures the most important interview-level idea: neural reranking over all candidates inside the same impression.

Pipeline:

```text
1. reuse the CatBoost candidate-level parquet features
2. group rows by impression_id
3. pad candidates in each impression to a batch tensor
4. project numeric features and categorical embeddings to d_model
5. apply TransformerEncoder across candidates
6. score each candidate article
7. optimize listwise softmax loss plus a small BCE auxiliary loss
```

50k/10k Transformer single-model result:

```text
transformer_ranker_50k_firstplace_v2_click_priors_gpu
AUC      0.881590
avgAUC   0.841732
MRR      0.645827
NDCG@5   0.712061
NDCG@10  0.729474
```

The single Transformer is below the best CatBoost ensemble on NDCG@10, but it has strong global AUC and a different ranking distribution. When blended with the strongest 50k CatBoost ensemble:

```text
blend_zscore_50k_oldbest_two_transformers_fine
AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

Previous best 50k local result:

```text
blend_zscore_top3_50k_fine3
AUC      0.850883
avgAUC   0.840771
MRR      0.651414
NDCG@5   0.716662
NDCG@10  0.732913
```

Delta:

```text
avgAUC   +0.008314
MRR      +0.011396
NDCG@5   +0.010604
NDCG@10  +0.009536
```

Interpretation:

```text
CatBoost wins on engineered freshness/trend/history features.
The Transformer adds within-impression candidate interaction and a complementary neural score.
The final gain is mainly from model diversity, which is exactly why high-ranking RecSys solutions use ensembles/stacking.
```

## Current Status

Reproduced:

```text
candidate-level ranking pipeline
CatBoostRanker with group_id = impression_id
article/freshness/history/trend/context/log features
first-place-style recent in-view features
first-place-style history transition features
first-place-style click prior features
z-score blending of multiple CatBoost rankers
lightweight candidate-set Transformer reranker
CatBoost + Transformer z-score ensemble
```

Not yet fully reproduced:

```text
full first-place candidate generation
LightGBM branch
pseudo-label training
multi-fold OOF stacking
final submission pipeline
```

Best local result is now the 50k CatBoost + Transformer z-score blend:

```text
AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```
