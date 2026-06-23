# RecSys 2024 CTR Experiments

## Demo Baseline

| Experiment | Config | Change | avgAUC | AUC | logloss | MRR | NDCG@5 | NDCG@10 | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | `config/DIN_ebnerd_demo_x1_tuner_config_01.yaml` | full demo DIN features | 0.706649 | 0.687588 | 0.275010 | 0.476060 | 0.533987 | 0.580228 | current checkpoint re-eval |

## Ablation Plan

| Experiment | Config | Question |
| --- | --- | --- |
| no_user_profile | `config/ablation/DIN_demo_ablate_no_user_profile.yaml` | How much do user profile/context features help beyond user_id and history? |
| no_time | `config/ablation/DIN_demo_ablate_no_time.yaml` | How much do publish/impression time features help? |
| id_history_only | `config/ablation/DIN_demo_ablate_id_history_only.yaml` | How much does DIN need multi-field history beyond article_id history? |
| no_text_tags | `config/ablation/DIN_demo_ablate_no_text_tags.yaml` | How much do article text/tag sequence features help? |

## Commands

Run one ablation on GPU:

```powershell
$env:PYTHONPATH=(Resolve-Path .deps).Path
python .\tools\run_ablation.py no_time --gpu 0
```

Regenerate ablation configs:

```powershell
$env:PYTHONPATH=(Resolve-Path .deps).Path
python .\tools\create_demo_ablation_configs.py
```

Fast ablation configs live in `config/ablation_fast/` and use `epochs: 2` for quick screening.
Use `--full` with `tools/run_ablation.py` to run the 5-epoch config.

## Results

| Experiment | avgAUC | AUC | logloss | MRR | NDCG@5 | NDCG@10 | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no_user_profile | 0.704032 | 0.681882 | 0.272655 | 0.475330 | 0.532858 | 0.579210 | Removing profile/context features slightly improves avgAUC on demo, but worsens global AUC/logloss. |
| no_time |  |  |  |  |  |  |  |
| id_history_only |  |  |  |  |  |  |  |
| no_text_tags |  |  |  |  |  |  |  |

## Fast Sweep Results

| Experiment | avgAUC | AUC | logloss | MRR | NDCG@5 | NDCG@10 | Keep? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fast_no_user_profile |  |  |  |  |  |  |  |
| fast_no_time | 0.599832 | 0.626007 | 0.278317 | 0.368271 | 0.414781 | 0.485973 | Yes: time features are important; full run is useful. |
| fast_id_history_only | 0.679000 | 0.661177 | 0.275127 | 0.443084 | 0.501289 | 0.552504 | Maybe: multi-field history appears useful. |
| fast_no_text_tags |  |  |  |  |  |  |  |

## CatBoost / FeatureSalad Reproduction

This branch follows the Polimi FeatureSalad idea: convert each impression into candidate-level tabular rows, build article/user/history/time features, and train a group-aware ranking model with `impression_id` as the query group.

Local scripts:

```powershell
$env:PYTHONPATH=(Resolve-Path .deps).Path
python .\tools\build_catboost_dataset.py --train-impressions 5000 --valid-impressions 1000 --output-dir data\catboost_local_5k
python .\tools\train_catboost_ranker.py --dataset-dir data\catboost_local_5k --output-dir experiments\catboost_ranker_5k
```

| Experiment | Train impressions | Valid impressions | Rows train/valid | AUC | avgAUC | MRR | NDCG@5 | NDCG@10 | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost_ranker_debug | 1,000 | 300 | 11,092 / 3,667 | 0.642467 | 0.718250 | 0.475663 | 0.523849 | 0.576763 | Pipeline sanity check. |
| catboost_ranker_5k | 5,000 | 1,000 | 54,527 / 11,680 | 0.677537 | 0.711460 | 0.471614 | 0.530225 | 0.584805 | First local FeatureSalad-style ranker. |
| catboost_ranker_20k_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.698952 | 0.732871 | 0.507605 | 0.570781 | 0.608985 | GPU training with future popularity features. |
| catboost_ranker_20k_no_future_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.698508 | 0.726265 | 0.497297 | 0.561934 | 0.602436 | Removed `total_inviews`, `total_pageviews`, `total_read_time`, and derived future popularity ratios. |
| catboost_ranker_20k_content_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.708721 | 0.737662 | 0.515541 | 0.579310 | 0.615803 | Added FeatureSalad-style content TF-IDF similarities. |
| catboost_ranker_20k_content_svd_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.711958 | 0.739074 | 0.516505 | 0.580416 | 0.615997 | Added content TF-IDF + first-place-style CountVectorizer/SVD similarities. |
| catboost_ranker_50k_gpu | 50,000 | 10,000 | 550,966 / 112,096 | 0.703636 | 0.745213 | 0.515566 | 0.580761 | 0.618212 | Larger GPU run; metrics continue to improve with scale. |
| catboost_debug_inview_trend_gpu | 1,000 | 300 | 11,092 / 3,667 | 0.771929 | 0.790412 | 0.575634 | 0.636154 | 0.666437 | Sanity check for in-view exposure/trend features. |
| catboost_ranker_20k_inview_trend_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.805246 | 0.801893 | 0.599657 | 0.667982 | 0.688387 | Added leaderboard-style in-view trend/exposure features. |
| catboost_ranker_20k_inview_rolling_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.811212 | 0.807158 | 0.604345 | 0.671462 | 0.692185 | Added first-place-style rolling article trend features. |
| catboost_ranker_20k_inview_rolling_user_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.818333 | 0.811696 | 0.609111 | 0.675226 | 0.696320 | Added user-article repeat exposure/read-time trend features. |
| catboost_ranker_20k_inview_rolling_user_history_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.818283 | 0.811368 | 0.607897 | 0.673841 | 0.695404 | Added recency/read-time weighted history interest; close but did not beat user trend baseline. |
| catboost_ranker_20k_inview_rolling_user_category_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.814523 | 0.806715 | 0.600737 | 0.667030 | 0.689972 | Added category/subcategory trend; did not improve, so excluded from best recipe. |
| catboost_ranker_20k_inview_content_svd_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.807859 | 0.804500 | 0.604073 | 0.672272 | 0.691803 | Combined in-view trend with TF-IDF + SVD content similarity. |
| catboost_ranker_20k_inview_contrastive_gpu | 20,000 | 5,000 | 219,836 / 57,011 | 0.803626 | 0.801575 | 0.598403 | 0.667674 | 0.687477 | Added contrastive-vector user-history similarity; useful but did not beat trend-only. |
| catboost_ranker_50k_inview_trend_gpu | 50,000 | 10,000 | 550,966 / 112,096 | 0.811091 | 0.805977 | 0.607120 | 0.675689 | 0.695802 | 300-iteration in-view trend run. |
| catboost_ranker_50k_inview_rolling_gpu | 50,000 | 10,000 | 550,966 / 112,096 | 0.816324 | 0.812703 | 0.612952 | 0.680822 | 0.700168 | 300-iteration rolling trend run. |
| catboost_ranker_50k_inview_rolling_user_gpu | 50,000 | 10,000 | 550,966 / 112,096 | 0.822120 | 0.815663 | 0.614938 | 0.683211 | 0.702323 | 300-iteration rolling trend + user-article trend run. |
| catboost_ranker_50k_sprint_v1_gpu | 50,000 | 10,000 | 550,966 / 112,096 | 0.831237 | 0.817749 | 0.617079 | 0.685081 | 0.703803 | 300-iteration sprint package: extended rolling windows + impression context ranks + log/interactions. |
| catboost_ranker_50k_inview_trend_gpu_long | 50,000 | 10,000 | 550,966 / 112,096 | 0.821892 | 0.815428 | 0.618553 | 0.686388 | 0.705454 | 800 iterations; validation curve was still improving. |
| catboost_ranker_50k_inview_trend_gpu_1500 | 50,000 | 10,000 | 550,966 / 112,096 | 0.826196 | 0.819724 | 0.623124 | 0.690862 | 0.709662 | Current best local validation result; 1500 iterations with overfitting detector. |
| catboost_ranker_50k_inview_trend_gpu_3000 | 50,000 | 10,000 | 550,966 / 112,096 | 0.832385 | 0.825793 | 0.631674 | 0.698807 | 0.717177 | 3000 iterations; still improved. |
| catboost_ranker_50k_inview_trend_gpu_5000 | 50,000 | 10,000 | 550,966 / 112,096 | 0.833476 | 0.827727 | 0.634505 | 0.701404 | 0.719502 | Overfitting detector selected iteration 3846. |
| catboost_ranker_50k_inview_rolling_gpu_5000 | 50,000 | 10,000 | 550,966 / 112,096 | 0.839751 | 0.834562 | 0.642694 | 0.708757 | 0.725689 | Rolling article trend + 5000 cap. |
| catboost_ranker_50k_inview_rolling_user_gpu_5000 | 50,000 | 10,000 | 550,966 / 112,096 | 0.846426 | 0.838108 | 0.645408 | 0.711651 | 0.728525 | Article trend + user-article trend + 5000 cap. |
| catboost_ranker_50k_sprint_v1_gpu_5000 | 50,000 | 10,000 | 550,966 / 112,096 | 0.851724 | 0.839914 | 0.650784 | 0.716163 | 0.732364 | Current best local validation result; sprint feature package + 5000 cap. |
| blend_zscore_top3_50k | 50,000 | 10,000 | 112,096 valid rows | 0.851192 | 0.840578 | 0.651125 | 0.716511 | 0.732650 | Coarse z-score blend of sprint/user/rolling rankers with weights 0.80/0.15/0.05. |
| blend_zscore_top3_50k_fine3 | 50,000 | 10,000 | 112,096 valid rows | 0.850883 | 0.840771 | 0.651414 | 0.716662 | 0.732913 | Current best local validation result by NDCG@10/MRR; fine z-score blend with weights 0.77/0.12/0.11. |

Top features in the 5k run: `article_age_days`, `article_age_hours`, `pageview_inview_ratio`, `total_inviews`, `n_candidates`, `hist_top_category_match`.

Top features in the 20k GPU run: `article_age_hours`, `article_age_days`, `pageview_inview_ratio`, `hist_top_category_match`, `total_inviews`, `n_candidates`.

Top features in the 50k GPU run: `article_age_hours`, `pageview_inview_ratio`, `article_age_days`, `total_inviews`, `hist_top_category_match`, `n_candidates`.

Top features in the 50k in-view trend run: `pageview_inview_ratio`, `article_age_hours`, `hist_same_category_ratio`, `article_hour_read_time_sum_rank_desc_in_impression`, `article_age_days`, `article_hour_inview_count_ratio_in_impression`, `article_hour_inview_count_rank_desc_in_impression`.

Top features in the 50k rolling + user trend run: `pageview_inview_ratio`, `hist_same_category_ratio`, `category`, `article_age_hours`, `article_hour_inview_user_count`, `user_article_roll_count_past_all_rank_desc_in_impression`, `article_roll_count_past_future_1h_ratio_in_impression`.

Top features in the 50k sprint run: `popularity_x_hist_category_ratio`, `category`, `article_hour_inview_user_count`, `pageview_inview_ratio`, `user_article_roll_count_past_all_rank_desc_in_impression`, `future_popularity_score_ratio_context`, `premium_rank_asc_context`, `article_roll_count_past_2h_ratio_in_impression`, `article_roll_count_past_future_6h`.

Best blend: z-score weighted blend of `catboost_ranker_50k_sprint_v1_gpu_5000`, `catboost_ranker_50k_inview_rolling_user_gpu_5000`, and `catboost_ranker_50k_inview_rolling_gpu_5000` with weights `0.77 / 0.12 / 0.11`. A local four-model search gave zero weight to the older trend-only model, so it is excluded from the final blend.

Content similarity observation on 20k/5k:

```text
base:          avgAUC 0.732871, MRR 0.507605, NDCG@10 0.608985
+TF-IDF:       avgAUC 0.737662, MRR 0.515541, NDCG@10 0.615803
+TF-IDF+SVD:   avgAUC 0.739074, MRR 0.516505, NDCG@10 0.615997
```

Interpretation: content-history similarity features reproduce an important part of FeatureSalad/1st-place feature engineering. `multi_count_svd_sim`, `topics_tfidf_sim`, and `subcategory_tfidf_sim` become useful ranking signals, especially for top-k metrics.

In-view trend/exposure observation on 20k/5k:

```text
base:                    avgAUC 0.732871, MRR 0.507605, NDCG@10 0.608985
+TF-IDF+SVD:             avgAUC 0.739074, MRR 0.516505, NDCG@10 0.615997
+in-view trend:          avgAUC 0.801893, MRR 0.599657, NDCG@10 0.688387
+rolling trend:          avgAUC 0.807158, MRR 0.604345, NDCG@10 0.692185
+rolling+user trend:     avgAUC 0.811696, MRR 0.609111, NDCG@10 0.696320
+rolling+user+history:   avgAUC 0.811368, MRR 0.607897, NDCG@10 0.695404
+rolling+user+category:  avgAUC 0.806715, MRR 0.600737, NDCG@10 0.689972
+trend+TF-IDF+SVD:       avgAUC 0.804500, MRR 0.604073, NDCG@10 0.691803
20k sprint package:      avgAUC 0.813409, MRR 0.611099, NDCG@10 0.698246
50k + trend + 1500 iters avgAUC 0.819724, MRR 0.623124, NDCG@10 0.709662
50k + trend + 5000 cap avgAUC 0.827727, MRR 0.634505, NDCG@10 0.719502
50k + rolling + 5000 cap avgAUC 0.834562, MRR 0.642694, NDCG@10 0.725689
50k + rolling + user + 5000 cap avgAUC 0.838108, MRR 0.645408, NDCG@10 0.728525
50k sprint package + 5000 cap avgAUC 0.839914, MRR 0.650784, NDCG@10 0.732364
50k top3 z-score blend avgAUC 0.840578, MRR 0.651125, NDCG@10 0.732650
50k top3 z-score blend fine-tuned avgAUC 0.840771, MRR 0.651414, NDCG@10 0.732913
```

Interpretation: the largest jump comes from exposure/trend features, which is consistent with the first-place repository feature family that computes article appearance/read-time statistics and then ranks them within each `impression_id`. Rolling past/future windows add another clear gain over coarse hour/5-minute bucket aggregates. User-article repeat exposure/read-time features add a smaller but stable extra gain, capturing whether a user has repeatedly seen or engaged with the same candidate article. The sprint package adds three high-ROI groups: more rolling windows, candidate-set relative rank/ratio features, and log/interactions such as popularity times user category affinity; it improves all major ranking metrics over the previous best. A small top-3 blend further improves ranking stability, mainly on MRR/NDCG. Recency/read-time weighted history features were used by the model (`hist_same_category_read_time_ratio` appears in feature importance) but did not beat the simpler user-trend baseline, so they are kept behind `--with-history-interest`. Category/subcategory trend features did not help in the 20k screen, likely because article-level trend and category-history match already cover the useful signal while broad category aggregates add noise. Content similarity still adds a smaller but consistent improvement on top of trend features.

Contrastive embedding observation on 20k/5k:

```text
+in-view trend:        avgAUC 0.801893, MRR 0.599657, NDCG@10 0.688387
+trend+contrastive:    avgAUC 0.801575, MRR 0.598403, NDCG@10 0.687477
```

Interpretation: the simple "average user history embedding vs candidate embedding" feature is not enough to beat trend-only, although its read-time-weighted similarity appears in feature importance. A stronger embedding branch likely needs richer aggregation, item-KNN style features, or an ensemble layer.

Scaling observation:

```text
5k/1k  avgAUC: 0.711460, NDCG@10: 0.584805
20k/5k avgAUC: 0.732871, NDCG@10: 0.608985
50k/10k avgAUC: 0.745213, NDCG@10: 0.618212
50k/10k + in-view trend, 300 iters avgAUC: 0.805977, NDCG@10: 0.695802
50k/10k + in-view trend, 1500 iters avgAUC: 0.819724, NDCG@10: 0.709662
50k/10k + in-view trend, 5000 cap avgAUC: 0.827727, NDCG@10: 0.719502
50k/10k + rolling trend, 5000 cap avgAUC: 0.834562, NDCG@10: 0.725689
50k/10k + rolling + user trend, 5000 cap avgAUC: 0.838108, NDCG@10: 0.728525
50k/10k + sprint package, 5000 cap avgAUC: 0.839914, NDCG@10: 0.732364
50k/10k + top3 blend avgAUC: 0.840578, NDCG@10: 0.732650
```

Interpretation: the lightweight CatBoost pipeline benefits clearly from more impressions, but it is still far from the official FeatureSalad/full leaderboard setup because the feature set is much smaller and there is no LightGBM, neural model, or stacking layer yet.

Future-info ablation on 20k/5k:

```text
avgAUC: 0.732871 -> 0.726265 (-0.006606)
MRR:    0.507605 -> 0.497297 (-0.010308)
NDCG@5: 0.570781 -> 0.561934 (-0.008847)
NDCG@10:0.608985 -> 0.602436 (-0.006549)
```

Interpretation: future popularity features help, but in this lightweight feature set the dominant signal is still news freshness and user-history category match. The official high-score solutions use much richer future/past trend features, so this simple ablation is only the first step.

Important caveat: `CatBoostRanker` optimizes ranking loss and outputs ranking scores, not calibrated click probabilities. `sigmoid_logloss` in `metrics.json` is only a rough diagnostic; compare rankers mainly with `avgAUC`, `MRR`, and `NDCG`.

## Local Benchmark And External Comparison

Because Codabench submissions are stuck, the project uses a fixed local validation benchmark:

```text
Dataset: EB-NeRD large validation, sampled from the official validation split
Primary local run: 50,000 train impressions / 10,000 validation impressions
Metrics: AUC, avgAUC, MRR, NDCG@5, NDCG@10
Best local result so far:
AUC 0.876741, avgAUC 0.849084, MRR 0.662810, NDCG@5 0.727266, NDCG@10 0.742449
```

I checked the downloaded first-place and FeatureSalad repositories. Their READMEs describe training/inference workflows and validation prediction file paths, but do not publish directly comparable large-validation metric numbers. Therefore:

```text
1. Use our fixed local validation table for reproducible model-vs-model comparison.
2. Use the EB-NeRD paper and RecSys Challenge leaderboard as external target lines, not as directly comparable validation scores.
3. Explain the gap by data scale, feature richness, transductive/future trend features, and ensemble/stacking.
```

External reference target lines:

```text
EB-NeRD paper CatBoost_D: AUC 0.8805, MRR 0.7079, NDCG@5 0.7675, NDCG@10 0.7789
EB-NeRD paper Transformer: AUC 0.8864, MRR 0.7228, NDCG@5 0.7827, NDCG@10 0.7910
RecSys 2024 first-place hidden test: roughly AUC 0.8924, MRR 0.7327, NDCG@5 0.7905, NDCG@10 0.7985
```

## First-Place Feature Reproduction Update

I inspected the downloaded first-place repository under:

```text
external/recsys-challenge-2024-1st-place-master
```

The first-place solution has three parts:

```text
kami       -> handcrafted features + CatBoost style rankers
kfujikawa  -> Transformer / pseudo-label neural models
sugawarya  -> weighted mean / stacking / final submission
```

The current local project is closest to the `kami` CatBoost path, so I first reproduced two portable first-place-style feature families:

```text
--with-recent-inview
  whether a candidate appeared in the user's previous 1/2/5/10/20 impressions

--with-transition-features
  article-to-article transition probability from the user's last historical article to the candidate
```

Implementation:

```text
tools/build_catboost_dataset.py
reports/first_place_reproduction.md
```

Fair 20k/5k comparison with the same 5000-iteration CatBoost config:

```text
20k sprint v1:
avgAUC 0.830888, MRR 0.631830, NDCG@5 0.698972, NDCG@10 0.716249

20k first-place-style v1:
avgAUC 0.833728, MRR 0.635732, NDCG@5 0.703138, NDCG@10 0.719986

Delta:
avgAUC +0.002840
MRR    +0.003902
NDCG@5 +0.004166
NDCG@10 +0.003737
```

Interpretation: the migrated recent exposure/transition features produce a stable small gain. Feature importance shows the gain mainly comes from `seen_prev_inview_*`; transition-probability features are currently sparse and much weaker. The main performance driver remains freshness, exposure trend, rolling past/future popularity, and within-impression relative rank/ratio features.

Second first-place feature migration:

```text
--with-click-priors
```

This reproduces the idea behind `kami/features/a_click_ranking`, `a_click_ratio`, and `a_click_ratio_multi`: estimate article/category/subcategory/topic/entity popularity priors from clicked history.

20k/5k result with the same 5000-iteration config:

```text
20k first-place-style v1:
avgAUC 0.833728, MRR 0.635732, NDCG@5 0.703138, NDCG@10 0.719986

20k first-place-style v2 + click priors:
avgAUC 0.834050, MRR 0.635673, NDCG@5 0.702348, NDCG@10 0.719929

20k z-score blend of v1/v2:
avgAUC 0.834126, MRR 0.636798, NDCG@5 0.703898, NDCG@10 0.720941
```

Interpretation: click priors improve global AUC/logloss but do not improve the best single-model top-k ranking metric. Blending recovers the benefit, which means click priors are complementary to freshness/trend features rather than a replacement for them.

50k scale check:

```text
50k first-place-style v2 + click priors:
AUC 0.855990, avgAUC 0.839099, MRR 0.647927, NDCG@5 0.713863, NDCG@10 0.730240

50k top3 + click-prior directed z-score search:
best NDCG@10 remains click-prior weight = 0
```

Interpretation: click priors produced the highest single-model global AUC so far, but did not improve final top-k ranking at 50k. For the resume/interview story, this is still valuable: it shows an ablation where a plausible first-place feature helps probability separation but is not selected by the final ranking-oriented ensemble.

## Transformer Reranker Update

I added a lightweight candidate-set Transformer reranker:

```text
tools/train_transformer_ranker.py
```

This branch uses the existing CatBoost candidate-level feature tables. For each `impression_id`, it pads all candidate articles in the impression, projects numeric and categorical features into a shared hidden space, runs a TransformerEncoder across the candidate set, and trains with a listwise softmax objective plus a small BCE auxiliary loss.

20k/5k result:

```text
20k CatBoost v1/v2 z-score blend:
AUC 0.848530, avgAUC 0.834126, MRR 0.636798, NDCG@5 0.703898, NDCG@10 0.720941

20k CatBoost v1/v2 + Transformer blend:
AUC 0.866580, avgAUC 0.837845, MRR 0.642309, NDCG@5 0.708488, NDCG@10 0.725684
```

50k/10k result:

```text
50k Transformer single model, 5 epochs:
AUC 0.881590, avgAUC 0.841732, MRR 0.645827, NDCG@5 0.712061, NDCG@10 0.729474

50k old top-3 CatBoost blend:
AUC 0.850883, avgAUC 0.840771, MRR 0.651414, NDCG@5 0.716662, NDCG@10 0.732913

50k old top-3 CatBoost blend + two Transformer checkpoints:
AUC 0.876741, avgAUC 0.849084, MRR 0.662810, NDCG@5 0.727266, NDCG@10 0.742449
```

Best 50k fusion weights:

```text
oldbest CatBoost ensemble: 0.57
Transformer 5-epoch checkpoint: 0.01
Transformer 10-epoch checkpoint: 0.42
```

Interpretation: the Transformer single model is not the best top-k ranker by itself, but it is highly complementary to CatBoost. CatBoost is very strong on hand-built freshness, trend, and prior features; the Transformer adds within-impression candidate interaction and a different score distribution. This is a strong interview story because the gain comes from model diversity, not just adding another tree model.
