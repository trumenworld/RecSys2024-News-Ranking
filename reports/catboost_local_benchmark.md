# Local Ranking Benchmark

Primary comparison rule: compare local models on the same sampled EB-NeRD validation split with the same ranking metrics. External paper/leaderboard rows are target lines, not direct validation comparisons.

## Local Experiments

| Experiment | AUC | avgAUC | MRR | NDCG@5 | NDCG@10 | LogLoss diagnostic |
| --- | --- | --- | --- | --- | --- | --- |
| blend_zscore_50k_oldbest_two_transformers | 0.876741 | 0.849084 | 0.662810 | 0.727266 | 0.742449 | 0.692871 |
| blend_zscore_50k_oldbest_two_transformers_fine | 0.876741 | 0.849084 | 0.662810 | 0.727266 | 0.742449 | 0.692871 |
| blend_zscore_50k_oldbest_clickprior_transformer_e10 | 0.876454 | 0.848977 | 0.662719 | 0.727055 | 0.742377 | 0.693014 |
| blend_zscore_50k_oldbest_clickprior_transformer_fine | 0.876922 | 0.848298 | 0.660810 | 0.725707 | 0.740672 | 0.691789 |
| blend_zscore_50k_oldbest_clickprior_transformer | 0.877129 | 0.848242 | 0.660730 | 0.725605 | 0.740578 | 0.691695 |
| blend_zscore_50k_oldbest_transformer | 0.878884 | 0.848614 | 0.660529 | 0.725372 | 0.740553 | 0.690923 |
| blend_zscore_top3_50k_fine2 | 0.850883 | 0.840771 | 0.651414 | 0.716662 | 0.732913 | 0.705088 |
| blend_zscore_top3_50k_fine3 | 0.850883 | 0.840771 | 0.651414 | 0.716662 | 0.732913 | 0.705088 |
| blend_zscore_top3_plus_clickprior_50k_direct | 0.850883 | 0.840771 | 0.651414 | 0.716662 | 0.732913 | 0.705088 |
| blend_zscore_top4_50k_local | 0.850815 | 0.840809 | 0.651369 | 0.716627 | 0.732822 | 0.705090 |
| blend_zscore_top3_50k_fine | 0.850990 | 0.840657 | 0.651200 | 0.716603 | 0.732717 | 0.705096 |
| blend_zscore_top3_50k | 0.851192 | 0.840578 | 0.651125 | 0.716511 | 0.732650 | 0.705121 |
| blend_raw_top3_50k | 0.851185 | 0.840572 | 0.651120 | 0.716507 | 0.732646 | 0.400812 |
| blend_rank_top3_50k | 0.849895 | 0.840108 | 0.650943 | 0.716217 | 0.732596 | 0.934533 |
| catboost_ranker_50k_sprint_v1_gpu_5000 | 0.851724 | 0.839914 | 0.650784 | 0.716163 | 0.732364 | 0.399300 |
| catboost_ranker_50k_firstplace_v2_click_priors_gpu_5000 | 0.855990 | 0.839099 | 0.647927 | 0.713863 | 0.730240 | 0.396413 |
| transformer_ranker_50k_firstplace_v2_click_priors_gpu | 0.881590 | 0.841732 | 0.645827 | 0.712061 | 0.729474 | 0.215629 |
| transformer_ranker_50k_firstplace_v2_click_priors_gpu_e10 | 0.879158 | 0.840467 | 0.646292 | 0.712643 | 0.729394 | 0.216323 |
| catboost_ranker_50k_inview_rolling_user_gpu_5000 | 0.846426 | 0.838108 | 0.645408 | 0.711651 | 0.728525 | 0.409344 |
| catboost_ranker_50k_inview_rolling_gpu_5000 | 0.839751 | 0.834562 | 0.642694 | 0.708757 | 0.725689 | 0.418455 |
| blend_zscore_20k_catboost_transformer_v2_fine | 0.866580 | 0.837845 | 0.642309 | 0.708488 | 0.725684 | 0.697512 |
| blend_zscore_20k_catboost_transformer_v2_direct | 0.865472 | 0.837447 | 0.641998 | 0.708104 | 0.725257 | 0.697889 |
| blend_zscore_20k_catboost_transformer_direct | 0.861822 | 0.836639 | 0.639773 | 0.706707 | 0.723551 | 0.698371 |
| blend_zscore_20k_firstplace_v1_v2 | 0.848530 | 0.834126 | 0.636798 | 0.703898 | 0.720941 | 0.706172 |
| blend_zscore_20k_firstplace_v1_v2_fine | 0.848530 | 0.834126 | 0.636798 | 0.703898 | 0.720941 | 0.706172 |
| catboost_ranker_20k_firstplace_v1_gpu_5000 | 0.844258 | 0.833728 | 0.635732 | 0.703138 | 0.719986 | 0.403919 |
| catboost_ranker_20k_firstplace_v2_click_priors_gpu_5000 | 0.849632 | 0.834050 | 0.635673 | 0.702348 | 0.719929 | 0.395777 |
| catboost_ranker_50k_inview_trend_gpu_5000 | 0.833476 | 0.827727 | 0.634505 | 0.701404 | 0.719502 | 0.431545 |
| catboost_ranker_50k_inview_trend_gpu_3000 | 0.832385 | 0.825793 | 0.631674 | 0.698807 | 0.717177 | 0.437720 |
| catboost_ranker_20k_sprint_v1_gpu_5000 | 0.842860 | 0.830888 | 0.631830 | 0.698972 | 0.716249 | 0.417572 |
| transformer_ranker_20k_firstplace_v2_click_priors_gpu | 0.869200 | 0.829459 | 0.628983 | 0.697193 | 0.714814 | 0.233425 |
| transformer_ranker_20k_firstplace_v1_gpu | 0.872274 | 0.826592 | 0.625346 | 0.693951 | 0.712464 | 0.217540 |
| transformer_ranker_20k_firstplace_v1_gpu_e10 | 0.872275 | 0.826607 | 0.625295 | 0.693912 | 0.712423 | 0.217546 |
| catboost_ranker_50k_inview_trend_gpu_1500 | 0.826196 | 0.819724 | 0.623124 | 0.690862 | 0.709662 | 0.462341 |
| catboost_ranker_50k_inview_trend_gpu_long | 0.821892 | 0.815428 | 0.618553 | 0.686388 | 0.705454 | 0.472103 |
| catboost_ranker_50k_sprint_v1_gpu | 0.831237 | 0.817749 | 0.617079 | 0.685081 | 0.703803 | 0.478463 |
| catboost_ranker_50k_inview_rolling_user_gpu | 0.822120 | 0.815663 | 0.614938 | 0.683211 | 0.702323 | 0.488418 |
| catboost_ranker_50k_inview_rolling_gpu | 0.816324 | 0.812703 | 0.612952 | 0.680822 | 0.700168 | 0.495636 |
| catboost_ranker_20k_firstplace_v1_gpu | 0.827833 | 0.813991 | 0.611138 | 0.678785 | 0.698251 | 0.477320 |
| catboost_ranker_20k_sprint_v1_gpu | 0.827502 | 0.813409 | 0.611099 | 0.678666 | 0.698246 | 0.476956 |
| catboost_ranker_20k_inview_rolling_user_gpu | 0.818333 | 0.811696 | 0.609111 | 0.675226 | 0.696320 | 0.488526 |
| catboost_ranker_50k_inview_trend_gpu | 0.811091 | 0.805977 | 0.607120 | 0.675689 | 0.695802 | 0.502291 |
| catboost_ranker_20k_inview_rolling_user_history_gpu | 0.818283 | 0.811368 | 0.607897 | 0.673841 | 0.695404 | 0.488025 |
| catboost_ranker_20k_inview_rolling_gpu | 0.811212 | 0.807158 | 0.604345 | 0.671462 | 0.692185 | 0.495580 |
| catboost_ranker_20k_inview_content_svd_gpu | 0.807859 | 0.804500 | 0.604073 | 0.672272 | 0.691803 | 0.504582 |
| catboost_ranker_20k_inview_rolling_user_category_gpu | 0.814523 | 0.806715 | 0.600737 | 0.667030 | 0.689972 | 0.509018 |
| catboost_ranker_20k_inview_trend_gpu | 0.805246 | 0.801893 | 0.599657 | 0.667982 | 0.688387 | 0.507149 |
| catboost_ranker_20k_inview_contrastive_gpu | 0.803626 | 0.801575 | 0.598403 | 0.667674 | 0.687477 | 0.509488 |
| catboost_debug_inview_trend_gpu | 0.771929 | 0.790412 | 0.575634 | 0.636154 | 0.666437 | 0.481422 |
| catboost_debug_inview_rolling_gpu | 0.763880 | 0.789686 | 0.579931 | 0.640850 | 0.666306 | 0.538050 |
| catboost_debug_inview_contrastive_gpu | 0.768675 | 0.793402 | 0.571683 | 0.632382 | 0.661978 | 0.510899 |
| catboost_ranker_50k_gpu | 0.703636 | 0.745213 | 0.515566 | 0.580761 | 0.618212 | 0.624088 |
| catboost_ranker_20k_content_svd_gpu | 0.711958 | 0.739074 | 0.516505 | 0.580416 | 0.615997 | 0.614217 |
| catboost_ranker_20k_content_gpu | 0.708721 | 0.737662 | 0.515541 | 0.579310 | 0.615803 | 0.616508 |
| catboost_ranker_20k_gpu | 0.698952 | 0.732871 | 0.507605 | 0.570781 | 0.608985 | 0.625459 |
| catboost_ranker_20k_no_future_gpu | 0.698508 | 0.726265 | 0.497297 | 0.561934 | 0.602436 | 0.629094 |
| catboost_debug_click_priors_gpu | 0.703751 | 0.686443 | 0.473189 | 0.540912 | 0.585987 | 0.561221 |
| catboost_ranker_5k | 0.677537 | 0.711460 | 0.471614 | 0.530225 | 0.584805 | 0.761207 |
| catboost_debug | 0.642467 | 0.718250 | 0.475663 | 0.523849 | 0.576763 | 0.742465 |
| catboost_debug_content_svd_gpu | 0.662593 | 0.704867 | 0.474949 | 0.525267 | 0.572469 | 0.619204 |
| catboost_debug_gpu | 0.640654 | 0.698736 | 0.464352 | 0.517072 | 0.567465 | 0.622426 |
| catboost_debug_content_gpu | 0.651794 | 0.690715 | 0.443413 | 0.493166 | 0.551860 | 0.598983 |
| catboost_debug_firstplace_features_gpu | 0.675558 | 0.651200 | 0.419171 | 0.483318 | 0.543890 | 0.472641 |
| transformer_debug_click_priors | 0.567122 | 0.562335 | 0.367474 | 0.425706 | 0.494158 | 0.575214 |

## External Target Lines

| Reference | AUC | MRR | NDCG@5 | NDCG@10 | Note |
| --- | --- | --- | --- | --- | --- |
| EB-NeRD paper CatBoost_D | 0.880500 | 0.707900 | 0.767500 | 0.778900 | External hidden/test-style reference; not directly comparable to local validation. |
| EB-NeRD paper Transformer | 0.886400 | 0.722800 | 0.782700 | 0.791000 | External hidden/test-style reference; not directly comparable to local validation. |
| RecSys 2024 first place | 0.892400 | 0.732700 | 0.790500 | 0.798500 | Leaderboard hidden-test target line. |
