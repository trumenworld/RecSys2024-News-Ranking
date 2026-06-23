# CatBoostRanker 面试 Q&A 复习稿

## 目录

- [0. 一句话主线](#0-一句话主线)
- [1. 结果怎么讲](#1-结果怎么讲)
  - [Q：最终结果怎么样？](#q：最终结果怎么样？)
  - [Q：最大提升来自哪里？](#q：最大提升来自哪里？)
- [2. CatBoost Top3 是哪三个](#2-catboost-top3-是哪三个)
  - [1. catboost_ranker_50k_sprint_v1_gpu_5000](#1-catboostranker50ksprintv1gpu5000)
  - [2. catboost_ranker_50k_inview_rolling_user_gpu_5000](#2-catboostranker50kinviewrollingusergpu5000)
  - [3. catboost_ranker_50k_inview_rolling_gpu_5000](#3-catboostranker50kinviewrollinggpu5000)
  - [Q：为什么它们是 top3？](#q：为什么它们是-top3？)
  - [Q：这三个 top3 模型的核心区别是什么？](#q：这三个-top3-模型的核心区别是什么？)
- [3. Sprint 是什么](#3-sprint-是什么)
  - [面试回答](#面试回答)
- [4. 最有用的特征分别属于什么](#4-最有用的特征分别属于什么)
- [4A. 量化消融结果速查](#4a-量化消融结果速查)
  - [20k/5k 主线消融](#20k5k-主线消融)
  - [50k/10k 扩展实验](#50k10k-扩展实验)
  - [其他重要消融](#其他重要消融)
  - [面试回答版本](#面试回答版本)
  - [1. 新闻新鲜度](#1-新闻新鲜度)
  - [2. 文章全局热度](#2-文章全局热度)
  - [3. In-view trend](#3-in-view-trend)
  - [4. Rolling trend](#4-rolling-trend)
  - [5. User trend](#5-user-trend)
  - [6. 候选集内 rank/ratio](#6-候选集内-rankratio)
  - [7. Log/interactions](#7-loginteractions)
  - [8. 内容相似度](#8-内容相似度)
  - [9. Embedding similarity](#9-embedding-similarity)
  - [10. Click priors](#10-click-priors)
- [5. 常见面试 Q&A](#5-常见面试-qa)
  - [Q：为什么 CatBoostRanker 适合这个任务？](#q：为什么-catboostranker-适合这个任务？)
  - [Q：为什么用 group_id=impression_id？](#q：为什么用-groupidimpressionid？)
  - [Q：为什么用 YetiRank？](#q：为什么用-yetirank？)
  - [Q：prediction_score 和 prediction_prob 区别？](#q：predictionscore-和-predictionprob-区别？)
  - [Q：AUC / avgAUC / MRR / NDCG 怎么看？](#q：auc-avgauc-mrr-ndcg-怎么看？)
  - [Q：为什么 rank/ratio 特征有效？](#q：为什么-rankratio-特征有效？)
  - [Q：为什么 Transformer 融合有效？](#q：为什么-transformer-融合有效？)
- [6. 面试总结版本](#6-面试总结版本)
- [7. 继续补充区](#7-继续补充区)

## 0. 一句话主线

这个项目是 RecSys 2024 EB-NeRD 新闻推荐排序任务。我的主线是：先把原始曝光日志展开成 candidate-level 样本，再用 CatBoostRanker 以 `impression_id` 为 group 做组内排序；通过新闻新鲜度、曝光趋势、rolling trend、用户-文章重复曝光、候选集内 rank/ratio、热度 × 用户兴趣交互等特征提升排序效果，最后用 CatBoost 和 Transformer 做 z-score 融合。

最终本地最好结果：

```text
CatBoost + Transformer blend
avgAUC  0.8491
MRR     0.6628
NDCG@10 0.7424
```

## 1. 结果怎么讲

### Q：最终结果怎么样？

固定本地验证集上：

```text
Base CatBoost 20k:
avgAUC 0.7329, MRR 0.5076, NDCG@10 0.6090

+ in-view trend 20k:
avgAUC 0.8019, MRR 0.5997, NDCG@10 0.6884

Best single CatBoost 50k sprint:
avgAUC 0.8399, MRR 0.6508, NDCG@10 0.7324

CatBoost top3 z-score blend:
avgAUC 0.8408, MRR 0.6514, NDCG@10 0.7329

CatBoost + Transformer blend:
avgAUC 0.8491, MRR 0.6628, NDCG@10 0.7424
```

回答时强调：这是本地固定验证切分的结果。外部论文和 leaderboard 数字只能作为目标线，不能直接硬比。

### Q：最大提升来自哪里？

最大提升来自 `in-view trend / exposure trend`：

```text
base:           NDCG@10 0.6090
+in-view trend: NDCG@10 0.6884
```

原因：新闻推荐强依赖时效性和实时热度。当前文章是否正在被大量曝光、是否被很多用户看到、是否贡献阅读时长，是非常强的点击信号。

## 2. CatBoost Top3 是哪三个

这里的 CatBoost top3 指 50k 规模下三个互补的 CatBoostRanker 做 z-score 加权融合。

最优权重大约：

```text
0.77 / 0.12 / 0.11
```

三个模型是：

```text
1. catboost_ranker_50k_sprint_v1_gpu_5000
2. catboost_ranker_50k_inview_rolling_user_gpu_5000
3. catboost_ranker_50k_inview_rolling_gpu_5000
```

### 1. `catboost_ranker_50k_sprint_v1_gpu_5000`

核心特征：

```text
extended rolling
impression context rank/ratio
log/interactions
```

特点：最强单个 CatBoost，top-k 指标最好。

为什么入选：它是主模型，负责大部分排序能力。

### 2. `catboost_ranker_50k_inview_rolling_user_gpu_5000`

核心特征：

```text
inview_trend
rolling_trend
user_trend
```

特点：强调用户-文章重复曝光和 rolling 热度。

为什么入选：补充用户级重复接触信号。

### 3. `catboost_ranker_50k_inview_rolling_gpu_5000`

核心特征：

```text
inview_trend
rolling_trend
```

特点：更纯的文章级 rolling 热度模型。

为什么入选：和 sprint/user 版本相关但不完全相同，融合后有稳定小增益。

### Q：为什么它们是 top3？

选择依据是本地验证集的 `avgAUC / MRR / NDCG@10` 和融合搜索。

三者都是强 CatBoost，但特征侧重点不同，预测分数并非完全同质：

```text
sprint v1：主力模型，综合特征最强
rolling_user：补用户-文章重复曝光
rolling：补更纯的文章级 rolling 热度趋势
```

融合后：

```text
single CatBoost NDCG@10: 0.7324
top3 blend NDCG@10:      0.7329
```

提升不大，但稳定。

### Q：这三个 top3 模型的核心区别是什么？

这三个模型的模型结构基本一样，都是：

```text
CatBoostRanker + YetiRank
```

区别主要在特征包侧重点。

#### 1. `catboost_ranker_50k_sprint_v1_gpu_5000`

这是主力模型，也是单模型里最强的一个。

它包含比较完整的高收益特征包：

```text
in-view trend
extended rolling windows
user/article trend
impression-level rank/ratio context
log/interactions
popularity_x_hist_category_ratio
```

特点：

```text
综合能力最强
既看文章当前热度
也看 rolling 时间窗
也看用户历史兴趣和候选集内相对优势
```

所以它在 top3 blend 里权重最大，大约是：

```text
0.77
```

#### 2. `catboost_ranker_50k_inview_rolling_user_gpu_5000`

这个模型重点是：

```text
in-view trend
rolling trend
user trend
```

比纯 rolling 多了 `user_article_*` 这类用户-文章重复曝光特征，例如：

```text
user_article_hour_inview_count
user_article_5min_inview_count
user_article_roll_count_past_all
user_article_roll_read_time_past_all
```

它回答的问题是：

```text
这个用户是不是反复看到过这篇文章？
这个用户和这篇文章之间有没有重复接触或阅读迹象？
```

所以它补的是用户级重复曝光信号。

#### 3. `catboost_ranker_50k_inview_rolling_gpu_5000`

这个模型更偏文章级趋势。

主要特征是：

```text
in-view trend
article rolling trend
```

例如：

```text
article_hour_inview_count
article_5min_inview_count
article_roll_count_past_1h
article_roll_count_future_1h
article_roll_read_time_past_future_all
```

它不强调用户-文章重复曝光，而是更专注于：

```text
这篇文章整体是不是正在变热？
过去/未来窗口里曝光和阅读趋势怎么样？
```

#### 面试回答版本

可以这样说：

> top3 都是 CatBoostRanker，但特征侧重点不同。sprint 是综合高收益特征包，rolling_user 强调用户-文章重复曝光，rolling 强调文章级时间窗热度。它们的排序分数有互补性，所以融合后比最强单模型略有提升。

## 3. Sprint 是什么

`sprint` 不是 CatBoost 官方术语，而是本项目里给一组“冲刺版高收益特征包”的实验命名。

它表示：把前面 ablation 验证有效的特征集中打包，用来快速冲高本地指标。

主要包含：

```text
1. extended rolling windows
   在 5min、1h 基础上扩展到 15min、30min、2h、6h、24h。

2. impression context rank/ratio
   对大量数值特征加组内 rank 和 ratio。

3. log/interactions
   加 log1p 长尾压缩，以及 popularity_x_hist_category_ratio 等交叉特征。

4. first-place-style feature migration
   后续 v1/v2 继续迁移 recent exposure、transition、click prior 等思路。
```

### 面试回答

可以说：

> sprint 是我在多轮 ablation 后整理的一版高收益特征组合，不是一个新模型。它把 rolling windows、候选集内相对特征、log/interactions 等集中加入 CatBoostRanker，因此比单独的 in-view/rolling baseline 更强。

## 4. 最有用的特征分别属于什么

## 4A. 量化消融结果速查

注意：下面大部分是“特征族/特征包”的 ablation，不是严格单个 feature 的 ablation。面试里要说清楚：我用固定本地验证集比较同类实验，重点看 `avgAUC / MRR / NDCG@10`。

### 20k/5k 主线消融

```text
base
avgAUC 0.732871, MRR 0.507605, NDCG@10 0.608985

+ TF-IDF
avgAUC 0.737662, MRR 0.515541, NDCG@10 0.615803
Delta vs base:
avgAUC +0.004791, MRR +0.007936, NDCG@10 +0.006818

+ TF-IDF + SVD
avgAUC 0.739074, MRR 0.516505, NDCG@10 0.615997
Delta vs TF-IDF:
avgAUC +0.001412, MRR +0.000964, NDCG@10 +0.000194
Delta vs base:
avgAUC +0.006203, MRR +0.008900, NDCG@10 +0.007012

+ in-view trend
avgAUC 0.801893, MRR 0.599657, NDCG@10 0.688387
Delta vs base:
avgAUC +0.069022, MRR +0.092052, NDCG@10 +0.079402

+ rolling trend
avgAUC 0.807158, MRR 0.604345, NDCG@10 0.692185
Delta vs in-view trend:
avgAUC +0.005265, MRR +0.004688, NDCG@10 +0.003798

+ rolling + user trend
avgAUC 0.811696, MRR 0.609111, NDCG@10 0.696320
Delta vs rolling trend:
avgAUC +0.004538, MRR +0.004766, NDCG@10 +0.004135

+ rolling + user + history-interest
avgAUC 0.811368, MRR 0.607897, NDCG@10 0.695404
Delta vs rolling + user:
avgAUC -0.000328, MRR -0.001214, NDCG@10 -0.000916

+ rolling + user + category trend
avgAUC 0.806715, MRR 0.600737, NDCG@10 0.689972
Delta vs rolling + user:
avgAUC -0.004981, MRR -0.008374, NDCG@10 -0.006348

+ trend + TF-IDF + SVD
avgAUC 0.804500, MRR 0.604073, NDCG@10 0.691803
Delta vs in-view trend:
avgAUC +0.002607, MRR +0.004416, NDCG@10 +0.003416

20k sprint package
avgAUC 0.813409, MRR 0.611099, NDCG@10 0.698246
Delta vs rolling + user:
avgAUC +0.001713, MRR +0.001988, NDCG@10 +0.001926
```

### 50k/10k 扩展实验

```text
50k base
avgAUC 0.745213, NDCG@10 0.618212

50k + in-view trend, 5000 cap
avgAUC 0.827727, MRR 0.634505, NDCG@10 0.719502

50k + rolling trend, 5000 cap
avgAUC 0.834562, MRR 0.642694, NDCG@10 0.725689
Delta vs 50k + in-view trend:
avgAUC +0.006835, MRR +0.008189, NDCG@10 +0.006187

50k + rolling + user trend, 5000 cap
avgAUC 0.838108, MRR 0.645408, NDCG@10 0.728525
Delta vs 50k + rolling:
avgAUC +0.003546, MRR +0.002714, NDCG@10 +0.002836

50k sprint package + 5000 cap
avgAUC 0.839914, MRR 0.650784, NDCG@10 0.732364
Delta vs 50k + rolling + user:
avgAUC +0.001806, MRR +0.005376, NDCG@10 +0.003839

50k top3 z-score blend fine-tuned
avgAUC 0.840771, MRR 0.651414, NDCG@10 0.732913
Delta vs best single CatBoost:
avgAUC +0.000857, MRR +0.000630, NDCG@10 +0.000549

50k CatBoost + Transformer blend
avgAUC 0.849084, MRR 0.662810, NDCG@10 0.742449
Delta vs CatBoost top3:
avgAUC +0.008313, MRR +0.011396, NDCG@10 +0.009536
```

### 其他重要消融

```text
Future popularity features:
base -> no future info
avgAUC 0.732871 -> 0.726265  (-0.006606)
MRR    0.507605 -> 0.497297  (-0.010308)
NDCG@10 0.608985 -> 0.602436 (-0.006549)

Contrastive embedding similarity:
in-view trend -> trend + contrastive
avgAUC 0.801893 -> 0.801575  (-0.000318)
MRR    0.599657 -> 0.598403  (-0.001254)
NDCG@10 0.688387 -> 0.687477 (-0.000910)

First-place-style recent exposure / transition migration:
20k sprint v1 -> 20k first-place-style v1
avgAUC 0.830888 -> 0.833728  (+0.002840)
MRR    0.631830 -> 0.635732  (+0.003902)
NDCG@10 0.716249 -> 0.719986 (+0.003737)

Click priors:
20k first-place-style v1 -> v2 + click priors
avgAUC 0.833728 -> 0.834050  (+0.000322)
MRR    0.635732 -> 0.635673  (-0.000059)
NDCG@10 0.719986 -> 0.719929 (-0.000057)

20k v1/v2 blend:
NDCG@10 0.720941
Delta vs v1:
avgAUC +0.000398, MRR +0.001066, NDCG@10 +0.000955
```

### 面试回答版本

> 最大、最确定的增益来自 in-view trend，20k 上 NDCG@10 从 0.6090 到 0.6884，提升约 0.0794。rolling trend 在此基础上继续提升约 0.0038，user trend 再提升约 0.0041。content similarity 是小幅增益，TF-IDF + SVD 比 base 提升约 0.0070 NDCG@10。embedding cosine 这版没有提升。click prior 提升 AUC，但 top-k 基本不涨。最终 CatBoost top3 融合小幅提升，而 CatBoost + Transformer 融合带来约 0.0095 NDCG@10 的明显增益。

### 1. 新闻新鲜度

所属：

```text
time features / add_time_features
```

代表特征：

```text
article_age_hours
article_age_days
is_fresh_3h
is_fresh_24h
is_fresh_7d
```

作用：新闻越新，点击潜力通常越强。

### 2. 文章全局热度

所属：

```text
article popularity / load_articles
```

代表特征：

```text
pageview_inview_ratio
readtime_pageview_ratio
future_popularity_score
total_inviews
total_pageviews
total_read_time
```

作用：衡量文章历史吸引力和阅读质量。

### 3. In-view trend

所属：

```text
inview_trend / add_inview_trend_features
```

代表特征：

```text
article_inview_count
article_inview_user_count
article_inview_read_time_sum
article_inview_read_time_mean
article_hour_inview_count
article_hour_inview_user_count
article_5min_inview_count
article_candidate_position_mean
```

作用：文章在当前数据切片里是否正在被大量曝光、被多少用户看到、是否贡献阅读时长。

这是最大增益特征族。

### 4. Rolling trend

所属：

```text
rolling_trend / add_article_rolling_trend_features
```

代表特征：

```text
article_roll_count_past_5m
article_roll_count_future_5m
article_roll_count_past_future_5m
article_roll_count_past_1h
article_roll_count_future_1h
article_roll_read_time_past_1h
article_roll_read_time_future_1h
article_roll_count_past_future_all
```

如果开启 extended rolling：

```text
15min, 30min, 2h, 6h, 24h
```

作用：按时间窗口捕捉文章热度变化。比简单小时桶更细。

### 5. User trend

所属：

```text
user_trend / add_user_article_trend_features
```

代表特征：

```text
user_article_hour_inview_count
user_article_hour_read_time_sum
user_article_5min_inview_count
user_article_5min_read_time_sum
user_article_roll_count_past_all
user_article_roll_read_time_past_all
user_article_roll_count_future_all
user_article_roll_count_past_future_all
```

作用：捕捉某个用户是否反复看到或接触同一篇文章。

### 6. 候选集内 rank/ratio

所属：

```text
rank/ratio context / add_rank_ratio_features
```

代表特征：

```text
*_rank_desc_in_impression
*_rank_asc_in_impression
*_ratio_in_impression
```

作用：把绝对值变成同一次 impression 内的相对优势。

例如：

```text
article_hour_inview_count = 100
```

单看不知道强不强。

如果同组候选总和是 200：

```text
ratio = 100 / 200 = 0.5
```

说明这篇文章占了当前候选组一半的小时热度。

### 7. Log/interactions

所属：

```text
log/interactions / add_log_features
```

代表特征：

```text
log1p_pageview_inview_ratio
log1p_article_age_hours
log1p_total_pageviews
log1p_total_read_time
popularity_x_hist_category_ratio
hour_trend_x_hist_category_ratio
log_age_x_position
```

其中最重要的是：

```text
popularity_x_hist_category_ratio
```

计算：

```text
pageview_inview_ratio * hist_same_category_ratio
```

含义：

```text
文章本身热门 × 用户历史喜欢这个类别
```

这是 50k sprint 里的 top feature。

### 8. 内容相似度

所属：

```text
content similarity / add_tfidf_similarity_features / add_svd_similarity_features
```

代表特征：

```text
category_tfidf_sim
subcategory_tfidf_sim
topics_tfidf_sim
entity_group_tfidf_sim
topics_count_svd_sim
multi_count_svd_sim
```

作用：候选文章内容标签和用户历史内容标签是否相似。

结果：有小幅增益，但不是主力。

```text
base:        NDCG@10 0.6090
+TF-IDF:     NDCG@10 0.6158
+TF-IDF+SVD: NDCG@10 0.6160
```

### 9. Embedding similarity

所属：

```text
embedding similarity / add_embedding_similarity_features
```

代表特征：

```text
contrastive_mean_embedding_cosine
contrastive_recent_embedding_cosine
contrastive_readtime_embedding_cosine
image_mean_embedding_cosine
image_recent_embedding_cosine
image_readtime_embedding_cosine
```

作用：用文章 embedding 和用户历史 embedding 的 cosine similarity 衡量兴趣匹配。

结果：当前简单平均聚合没有明显提升。

```text
+in-view trend:     NDCG@10 0.6884
+trend+contrastive: NDCG@10 0.6875
```

### 10. Click priors

所属：

```text
click priors / add_click_prior_features
```

代表特征：

```text
click_article_count
click_article_ratio
click_article_rank
click_category_ratio
click_topics_ratio_mean
click_entity_group_ratio_mean
```

作用：从历史点击里估计文章、类别、topic、entity 类型的点击先验。

结果：提高 AUC，但不一定提高 top-k。

```text
50k sprint:
AUC 0.8517, NDCG@10 0.7324

50k + click priors:
AUC 0.8560, NDCG@10 0.7302
```

解释：click prior 是全局热度先验，能提高正负样本全局区分能力；但同一次 impression 内最终排序更依赖新鲜度、短期趋势和用户上下文。

## 5. 常见面试 Q&A

### Q：为什么 CatBoostRanker 适合这个任务？

新闻推荐有强时效性、冷启动和大量结构化统计特征。

CatBoostRanker 可以直接利用：

```text
新闻新鲜度
曝光热度
rolling trend
用户历史聚合
候选集内相对 rank/ratio
```

并且可以用 `impression_id` 作为 group 做组内排序。

### Q：为什么用 `group_id=impression_id`？

因为任务目标是：

```text
在同一次 impression 的候选文章里，把用户点击的文章排到前面。
```

一个 impression 里有多篇候选文章，它们互相竞争。

`group_id=impression_id` 告诉 CatBoost：

```text
这些候选属于同一个 query group，ranking loss 应该在组内优化。
```

### Q：为什么用 YetiRank？

YetiRank 是 CatBoost 的 ranking loss，更贴近 NDCG/MRR 这类列表排序指标。

相比普通 Logloss，它不是只优化单点分类，而是优化组内排序质量。

### Q：prediction_score 和 prediction_prob 区别？

`prediction_score`：

```text
CatBoostRanker 输出的排序分数
无固定范围
可以为负数或正数
越大排序越靠前
```

`prediction_prob`：

```text
sigmoid(prediction_score)
范围在 0 到 1
只用于粗略 logloss 诊断
不是严格校准 CTR 概率
```

### Q：AUC / avgAUC / MRR / NDCG 怎么看？

`AUC`：

```text
全局样本级区分能力
```

`avgAUC`：

```text
每个 impression 内算 AUC，再平均
更贴近组内排序
```

`MRR`：

```text
第一个点击文章排得越靠前越高
```

`NDCG@5 / NDCG@10`：

```text
点击文章在 top-K 内排得越靠前越高
```

主要看：

```text
avgAUC / MRR / NDCG@10
```

`LogLoss diagnostic` 只是参考，因为 Ranker score 不是校准概率。

### Q：为什么 rank/ratio 特征有效？

推荐排序发生在同一个 impression 内。

原始特征只告诉模型绝对值，rank/ratio 告诉模型：

```text
这篇文章在本组候选里排第几？
它占这组候选总热度的多少？
```

这直接贴合排序目标。

### Q：为什么 Transformer 融合有效？

CatBoost 强在手工趋势和表格特征。

Transformer 强在候选集内部交互和另一种分数分布。

二者互补，z-score 融合后：

```text
CatBoost top3 NDCG@10:          0.7329
CatBoost + Transformer NDCG@10: 0.7424
```

## 6. 面试总结版本

可以这样说：

> 我通过 ablation 发现，新闻推荐里最关键的是时效性和曝光趋势特征。基础 CatBoost 的 NDCG@10 是 0.6090，加 in-view trend 后提升到 0.6884，这是最大增益。之后 rolling trend、user trend、候选集内 rank/ratio 和热度 × 用户兴趣交互继续带来提升。最强单个 CatBoost 到 NDCG@10 0.7324，CatBoost top3 融合到 0.7329。最后我加入 candidate-set Transformer，它单模型 top-k 不如 CatBoost，但和 CatBoost 互补，融合后 NDCG@10 到 0.7424。

## 7. 继续补充区

后续可以补：

```text
1. 每个实验的具体命令
2. 重点 feature importance 截图或表格
3. YetiRank / PairLogit / QuerySoftMax 对比
4. build_catboost_dataset.py 代码流程图
5. train_catboost_ranker.py 训练流程图
```
