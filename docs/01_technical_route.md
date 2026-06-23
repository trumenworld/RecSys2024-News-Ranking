# 技术路线和代码入口

这份文档讲“代码到底在做什么”。你面试前至少要把这份看懂。

## 1. 任务定义

EB-NeRD 是新闻推荐数据集。一次样本不是单篇新闻，而是一次曝光：

```text
user_id
impression_id
article_ids_inview = [候选新闻1, 候选新闻2, ...]
article_ids_clicked = [用户点击的新闻]
```

我们把一条曝光展开成多行：

```text
impression_id | user_id | candidate_article | target
----------------------------------------------------
1001          | 123     | 11                | 0
1001          | 123     | 12                | 1
1001          | 123     | 13                | 0
```

模型目标：在同一个 `impression_id` 内，把 `target=1` 的新闻排到更靠前。

## 2. Baseline DIN 做了什么

原始 reczoo baseline 基于 FuxiCTR 的 DIN。

核心代码：

```text
src/DIN.py
run_expid.py
run_param_tuner.py
config/DIN_ebnerd_demo_x1_tuner_config_01.yaml
```

DIN 的核心是 target-aware attention：

```text
候选新闻 embedding
  与
用户历史点击序列 embedding
  做 attention
  得到“针对当前候选新闻的用户兴趣向量”
  再和其他特征拼接
  送入 MLP
  输出 y_pred
```

它不是简单平均用户历史，而是“当前候选新闻是什么，就关注历史里和它更相关的内容”。

## 3. 为什么后来转向 CatBoostRanker

新闻推荐有明显冷启动：

```text
新文章很多
单个 article_id 历史样本少
纯 embedding 很难学充分
```

树模型适合吃大量结构化特征：

```text
新鲜度
热度趋势
候选位置
用户历史类别偏好
候选集内相对 rank
文章统计特征
```

所以我们参考 FeatureSalad/高分方案，做了 candidate-level 表格排序。

## 4. CatBoost 数据构建入口

主脚本：

```text
tools/build_catboost_dataset.py
```

典型命令：

```powershell
$env:PYTHONPATH=(Resolve-Path .\.deps).Path
python .\tools\build_catboost_dataset.py `
  --train-impressions 50000 `
  --valid-impressions 10000 `
  --output-dir data\catboost_50k_sprint_v1 `
  --with-inview-trend `
  --with-rolling-trend `
  --with-user-trend `
  --with-extended-rolling `
  --with-impression-context `
  --with-log-features
```

输出：

```text
data/catboost_50k_sprint_v1/train_ds.parquet
data/catboost_50k_sprint_v1/valid_ds.parquet
data/catboost_50k_sprint_v1/data_info.json
```

## 5. 主要特征族

基础文章和上下文特征：

```text
category
subcategory_first
premium
article_type
sentiment_score
title_len
body_len
device_type
impression_hour
impression_weekday
```

新鲜度特征：

```text
article_age_hours
article_age_days
is_fresh_3h
is_fresh_24h
is_fresh_7d
```

用户历史匹配：

```text
hist_len
hist_read_time_mean
hist_top_category
hist_last_category
hist_top_category_match
hist_last_category_match
hist_same_category_ratio
topics_history_jaccard
subcategory_history_jaccard
```

曝光/热度趋势：

```text
article_inview_count
article_hour_inview_count
article_5min_inview_count
article_roll_count_past_5m
article_roll_count_past_1h
article_roll_count_past_2h
article_roll_count_past_6h
article_roll_count_past_24h
```

用户-文章重复曝光：

```text
user_article_inview_count
user_article_read_time_sum
user_article_roll_count_past_all
user_article_roll_read_time_past_future_all
```

候选集内相对特征：

```text
*_rank_desc_context
*_rank_asc_context
*_ratio_context
```

这些特征回答的问题是：

```text
这篇文章在当前候选集里是不是更热？
是不是更新？
是不是更符合用户历史兴趣？
是不是在同组候选中有相对优势？
```

## 6. 训练入口

主脚本：

```text
tools/train_catboost_ranker.py
```

典型命令：

```powershell
python .\tools\train_catboost_ranker.py `
  --dataset-dir data\catboost_50k_sprint_v1 `
  --params config\catboost_ranker_gpu_5000.json `
  --output-dir experiments\catboost_ranker_50k_sprint_v1_gpu_5000 `
  --verbose 500
```

关键点：

```text
model = CatBoostRanker
loss_function = YetiRank
group_id = impression_id
eval_metric = NDCG@10
```

CatBoostRanker 输出的是 ranking score，不是严格校准的点击概率。

## 7. 融合入口

主脚本：

```text
tools/blend_catboost_predictions.py
```

CatBoost-only best 融合：

```powershell
python .\tools\blend_catboost_predictions.py `
  --mode zscore `
  --step 0.005 `
  --center 0.77,0.12,0.11 `
  --radius 0.02 `
  --output-dir experiments\blend_zscore_top3_50k_fine3 `
  --prediction sprint=experiments\catboost_ranker_50k_sprint_v1_gpu_5000\valid_predictions.parquet `
  --prediction user=experiments\catboost_ranker_50k_inview_rolling_user_gpu_5000\valid_predictions.parquet `
  --prediction rolling=experiments\catboost_ranker_50k_inview_rolling_gpu_5000\valid_predictions.parquet
```

CatBoost-only 权重：

```text
sprint_v1      0.77
rolling_user   0.12
rolling        0.11
```

四模型搜索时，旧的 trend-only 模型最优权重是 0，所以没有纳入最终融合。

当前最终 best 在这个 CatBoost ensemble 上继续融合两个 candidate-set Transformer checkpoint：

```text
oldbest CatBoost ensemble                         weight 0.57
transformer_ranker_50k_firstplace_v2_click_priors_gpu      weight 0.01
transformer_ranker_50k_firstplace_v2_click_priors_gpu_e10  weight 0.42
```

最终指标：

```text
AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

Transformer 单模型不是最强 top-k ranker，但它和 CatBoost 的预测分布差异大，能补充候选集内部交互信息，所以融合后 MRR/NDCG 明显高于纯 CatBoost ensemble。

## 8. 指标怎么算

`AUC`：

全局点击/未点击样本排序能力。

`avgAUC`：

先按 `impression_id` 分组，每组算 AUC，再平均。更贴近推荐场景。

`MRR`：

用户点击的第一篇新闻排在第几位。越靠前越好。

`NDCG@5 / NDCG@10`：

前 5 / 前 10 个位置的排序质量。点击新闻越靠前，收益越高。

`logloss`：

概率校准指标。对 CatBoostRanker 来说只是参考，因为 ranker 的 score 不是校准概率。

## 9. 当前核心结论

最有效的是趋势/热度类特征：

```text
base 50k/10k:
NDCG@10 0.618212

+ in-view trend:
NDCG@10 0.695802

+ rolling trend + 5000 cap:
NDCG@10 0.725689

+ user-article trend:
NDCG@10 0.728525

+ sprint package:
NDCG@10 0.732364

+ CatBoost top3 blend:
NDCG@10 0.732913

+ CatBoost + Transformer blend:
NDCG@10 0.742449
```

负结果也重要：

```text
category/subcategory trend 没有提升
history-interest 增强很接近，但没有超过 user-trend baseline
contrastive embedding 简单均值相似度没有超过 trend-only
```

这说明我们不是盲目堆特征，而是做了对照筛选。
