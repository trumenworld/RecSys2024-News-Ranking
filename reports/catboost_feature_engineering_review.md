# CatBoost 特征工程复习稿

## 目录

- [1. 面试总述](#1-面试总述)
- [2. 量化结果速查](#2-量化结果速查)
- [3. In-view Trend](#3-in-view-trend)
- [4. Rolling Trend](#4-rolling-trend)
- [5. User Trend](#5-user-trend)
- [6. 候选集内 Rank/Ratio](#6-候选集内-rankratio)
- [7. Log/Interaction 特征](#7-loginteraction-特征)
- [8. 新闻新鲜度和文章热度](#8-新闻新鲜度和文章热度)
- [9. Content Similarity](#9-content-similarity)
- [10. Click Priors](#10-click-priors)
- [11. Embedding Similarity](#11-embedding-similarity)
- [12. 最终面试总结](#12-最终面试总结)

## 1. 面试总述

这个项目里，CatBoostRanker 的主要提升不是来自复杂模型结构，而是来自新闻推荐场景下的强特征工程。最有价值的特征集中在四类：

1. 新闻时效性和全局热度。
2. In-view Trend，也就是文章在曝光日志里的实时热度。
3. Rolling Trend 和 User Trend，也就是多时间窗热度与用户-文章重复曝光。
4. 候选集内 rank/ratio 和热度 × 用户兴趣交叉特征。

一句话回答：

> 我通过消融实验发现，最大收益来自曝光趋势特征。基础 CatBoost 的 NDCG@10 是 0.6090，加 in-view trend 后到 0.6884；后续 rolling trend、user trend、候选集内 rank/ratio、log/interactions 继续提升，最强单个 CatBoost 到 NDCG@10 0.7324，CatBoost top3 融合到 0.7329。

## 2. 量化结果速查

下面是固定本地验证集上的主要对比。这里多数是特征族或特征包消融，不是严格单个 feature 的消融。

| 实验 | avgAUC | MRR | NDCG@10 | 相对上一阶段的核心变化 |
|---|---:|---:|---:|---|
| base 20k | 0.732871 | 0.507605 | 0.608985 | 基础文章/用户/时间特征 |
| + TF-IDF | 0.737662 | 0.515541 | 0.615803 | 内容标签相似度 |
| + TF-IDF + SVD | 0.739074 | 0.516505 | 0.615997 | SVD 隐含主题相似度 |
| + in-view trend | 0.801893 | 0.599657 | 0.688387 | 文章曝光趋势，最大提升 |
| + rolling trend | 0.807158 | 0.604345 | 0.692185 | 文章多时间窗热度 |
| + rolling + user trend | 0.811696 | 0.609111 | 0.696320 | 用户-文章重复曝光 |
| 20k sprint package | 0.813409 | 0.611099 | 0.698246 | extended rolling + rank/ratio + log/interactions |
| 50k sprint package + 5000 cap | 0.839914 | 0.650784 | 0.732364 | 更大训练规模和更强特征包 |
| 50k CatBoost top3 blend | 0.840771 | 0.651414 | 0.732913 | 三个互补 CatBoost 融合 |

关键 delta：

| 特征族/改动 | NDCG@10 提升 | 结论 |
|---|---:|---|
| base -> in-view trend | +0.079402 | 最大收益来源 |
| in-view trend -> rolling trend | +0.003798 | 文章 rolling 热度继续有效 |
| rolling trend -> rolling + user trend | +0.004135 | 用户-文章重复曝光有效 |
| base -> TF-IDF + SVD | +0.007012 | 内容相似度有小幅增益 |
| rolling + user -> sprint package | +0.001926 | rank/ratio、扩展窗口和交叉特征带来稳定小增益 |
| CatBoost single -> top3 blend | +0.000549 | 融合小幅提升 |

## 3. In-view Trend

对应函数：

```text
add_inview_trend_features()
```

这是最重要的特征族。它从当前训练/验证数据的曝光日志里统计文章的曝光热度、用户覆盖、阅读时长和候选位置。

代表特征：

```text
article_inview_count
article_inview_user_count
article_inview_session_count
article_inview_read_time_sum
article_inview_read_time_mean
article_inview_scroll_mean
article_candidate_position_mean
article_candidate_position_min
article_hour_inview_count
article_hour_inview_user_count
article_hour_read_time_sum
article_5min_inview_count
article_5min_inview_user_count
article_5min_read_time_sum
```

它回答的问题：

```text
这篇文章当前是不是正在被大量曝光？
有多少不同用户看到过它？
最近 1 小时或 5 分钟内它是否正在变热？
它在候选列表里通常排得靠前还是靠后？
它是否带来较多阅读时长？
```

为什么有效：

新闻推荐非常依赖实时性。一篇文章如果在近期被频繁展示、被很多用户看到、贡献较多阅读时长，通常说明它正在成为热点。这个信号比单纯文章 ID 或静态内容特征强得多。

量化结果：

```text
base:
avgAUC 0.732871, MRR 0.507605, NDCG@10 0.608985

+ in-view trend:
avgAUC 0.801893, MRR 0.599657, NDCG@10 0.688387

Delta:
avgAUC +0.069022
MRR    +0.092052
NDCG@10 +0.079402
```

面试回答：

> In-view trend 是最大提升来源。它把文章在曝光日志中的实时热度、用户覆盖、阅读时长和候选位置统计出来，并进一步做组内 rank/ratio。新闻推荐强依赖时效性，所以这类趋势特征非常有效。

## 4. Rolling Trend

对应函数：

```text
add_article_rolling_trend_features()
```

Rolling Trend 是文章级时间窗热度特征。它不只看某个小时或 5 分钟桶，而是按时间滚动窗口统计过去和未来一段时间内文章出现了多少次、贡献多少阅读时长。

代表特征：

```text
article_roll_count_past_all
article_roll_count_future_all
article_roll_count_past_future_all
article_roll_read_time_past_all
article_roll_read_time_future_all
article_roll_read_time_past_future_all

article_roll_count_past_5m
article_roll_count_future_5m
article_roll_count_past_future_5m
article_roll_read_time_past_5m
article_roll_read_time_future_5m
article_roll_read_time_past_future_5m

article_roll_count_past_1h
article_roll_count_future_1h
article_roll_count_past_future_1h
```

如果开启 extended rolling，还会有：

```text
15min, 30min, 2h, 6h, 24h
```

它回答的问题：

```text
这篇文章在过去 5 分钟、1 小时、2 小时里是否变热？
它未来窗口里是否还会继续被大量曝光？
它的阅读时长趋势是否上升？
```

量化结果：

```text
+ in-view trend:
NDCG@10 0.688387

+ rolling trend:
NDCG@10 0.692185

Delta:
NDCG@10 +0.003798
```

面试回答：

> Rolling trend 在 in-view trend 的基础上继续提升，因为它用更细的时间窗刻画新闻热度变化。新闻不是静态物品，某篇文章在过去几分钟或几小时是否正在变热，对点击排序很关键。

## 5. User Trend

对应函数：

```text
add_user_article_trend_features()
```

User Trend 是用户-文章级别的重复曝光和阅读特征。它关注的不是文章全局热度，而是某个用户和某篇文章之间是否有重复接触。

代表特征：

```text
user_article_hour_inview_count
user_article_hour_read_time_sum
user_article_5min_inview_count
user_article_5min_read_time_sum
user_article_roll_count_past_all
user_article_roll_read_time_past_all
user_article_roll_count_future_all
user_article_roll_read_time_future_all
user_article_roll_count_past_future_all
```

它回答的问题：

```text
这个用户之前是不是已经看到过这篇文章？
这个用户是否反复被推荐这篇文章？
这个用户对这篇文章是否有阅读时长贡献？
```

量化结果：

```text
+ rolling trend:
NDCG@10 0.692185

+ rolling + user trend:
NDCG@10 0.696320

Delta:
NDCG@10 +0.004135
```

面试回答：

> User trend 捕捉用户和文章之间的重复曝光。某个用户反复看到同一篇文章，可能说明系统持续认为它相关，也可能影响用户最终点击概率，所以它在 rolling trend 基础上带来稳定提升。

## 6. 候选集内 Rank/Ratio

对应函数：

```text
add_rank_ratio_features()
```

这个函数会把很多数值特征转换成同一个 impression 内的相对特征：

```text
*_rank_desc_in_impression
*_rank_asc_in_impression
*_ratio_in_impression
```

rank 表示当前候选文章在本次候选列表里排第几。

ratio 表示当前候选文章的某个特征值占本次候选列表总和的比例。

例子：

```text
一个 impression 里 article_hour_inview_count:
A: 100
B: 50
C: 30
D: 20

总和 = 200
A 的 ratio = 100 / 200 = 0.5
```

为什么有效：

推荐排序发生在一个候选集合内部。原始特征只告诉模型绝对值，rank/ratio 告诉模型当前文章在本组候选中是否相对更强。

量化结果：

rank/ratio 没有单独纯消融，但它是 sprint package 的核心组成之一：

```text
+ rolling + user trend:
NDCG@10 0.696320

20k sprint package:
NDCG@10 0.698246

Delta:
NDCG@10 +0.001926
```

面试回答：

> 这个任务本质是 impression 内排序，所以候选集内相对特征很重要。rank/ratio 能告诉模型某篇文章在当前候选组里是不是最热、最新或最匹配用户，而不仅是绝对值是多少。

## 7. Log/Interaction 特征

对应函数：

```text
add_log_features()
```

这组特征做两件事：

1. 对长尾计数和热度特征做 `log1p`。
2. 构造关键交叉特征。

代表特征：

```text
log1p_pageview_inview_ratio
log1p_article_age_hours
log1p_total_pageviews
log1p_total_read_time
log1p_article_hour_inview_count
log_age_x_position
popularity_x_hist_category_ratio
hour_trend_x_hist_category_ratio
```

最重要的是：

```text
popularity_x_hist_category_ratio
```

计算方式：

```text
pageview_inview_ratio * hist_same_category_ratio
```

含义：

```text
文章本身是否热门 × 用户是否喜欢这个类别
```

为什么有效：

单独热门不够，用户不喜欢这个类别也可能不点；单独喜欢类别也不够，文章本身吸引力弱也不一定点。这个交叉特征把文章吸引力和用户兴趣结合起来。

量化结果：

没有严格单特征消融，但在 50k sprint 模型中：

```text
popularity_x_hist_category_ratio
```

是 feature importance 里非常靠前的特征，甚至在一些 sprint 实验里排到第 1。

面试回答：

> log/interactions 的主要价值不只是 log 压缩，而是把热度和用户兴趣结合起来。`popularity_x_hist_category_ratio` 表示“热门文章是否刚好匹配用户历史类别偏好”，这是非常强的组合信号。

## 8. 新闻新鲜度和文章热度

对应函数：

```text
add_time_features()
load_articles()
```

代表特征：

```text
article_age_hours
article_age_days
is_fresh_3h
is_fresh_24h
is_fresh_7d
total_inviews
total_pageviews
total_read_time
pageview_inview_ratio
readtime_pageview_ratio
future_popularity_score
```

它回答的问题：

```text
文章发布多久了？
它是否足够新？
文章历史曝光和阅读表现如何？
曝光转阅读能力强不强？
```

量化结果：

future popularity 相关特征消融：

```text
base -> drop future info

avgAUC 0.732871 -> 0.726265
MRR    0.507605 -> 0.497297
NDCG@10 0.608985 -> 0.602436

Delta:
avgAUC -0.006606
MRR    -0.010308
NDCG@10 -0.006549
```

说明文章未来/全局热度信号有用，但最大收益仍然来自趋势特征。

面试回答：

> 新闻推荐里新鲜度是基础强特征，文章年龄、是否 3 小时内/24 小时内发布都很重要。全局热度如 pageview_inview_ratio 也有效，但相比实时曝光趋势，它不是最大收益来源。

## 9. Content Similarity

对应函数：

```text
add_tfidf_similarity_features()
add_svd_similarity_features()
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

它回答的问题：

```text
候选文章的 category/topic/entity 是否和用户历史看过的内容相似？
```

量化结果：

```text
base:
NDCG@10 0.608985

+ TF-IDF:
NDCG@10 0.615803
Delta +0.006818

+ TF-IDF + SVD:
NDCG@10 0.615997
Delta vs TF-IDF +0.000194
Delta vs base +0.007012
```

面试回答：

> 内容相似度有用，但不是主力。TF-IDF 带来主要提升，SVD 在 TF-IDF 基础上只补一点点。它适合作为用户兴趣匹配补充特征，但不如 trend 特征重要。

## 10. Click Priors

对应函数：

```text
add_click_prior_features()
```

代表特征：

```text
click_article_count
click_article_user_count
click_article_ratio
click_article_rank
click_category_ratio
click_topics_ratio_mean
click_entity_group_ratio_mean
```

它回答的问题：

```text
这篇文章、这个类别、这些 topic/entity 类型历史上是否容易被点击？
```

量化结果：

```text
20k first-place-style v1:
avgAUC 0.833728, MRR 0.635732, NDCG@10 0.719986

20k v2 + click priors:
avgAUC 0.834050, MRR 0.635673, NDCG@10 0.719929

Delta:
avgAUC +0.000322
MRR    -0.000059
NDCG@10 -0.000057
```

50k 上 click priors 提高 AUC，但 top-k 不如最强 sprint：

```text
50k sprint:
AUC 0.851724, NDCG@10 0.732364

50k + click priors:
AUC 0.855990, NDCG@10 0.730240
```

面试回答：

> Click prior 是全局历史点击先验，能增强全局 AUC，但不一定提升 NDCG@10。因为 impression 内最终排序更依赖新鲜度、短期趋势和用户上下文。

## 11. Embedding Similarity

对应函数：

```text
add_embedding_similarity_features()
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

量化结果：

```text
+ in-view trend:
NDCG@10 0.688387

+ trend + contrastive:
NDCG@10 0.687477

Delta:
NDCG@10 -0.000910
```

面试回答：

> 当前简单的用户历史 embedding 平均向量与候选 embedding cosine 没有提升。它在 feature importance 中有一点信号，但整体不如 trend 特征。更强的 embedding 分支可能需要 attention、item-KNN 或单独训练的 neural reranker。

## 12. 最终面试总结

可以这样总结：

> CatBoost 特征工程里，最大收益来自新闻实时曝光趋势。In-view trend 让 NDCG@10 从 0.6090 提到 0.6884，是最大提升。随后 rolling trend 和 user trend 分别补充文章级时间窗热度和用户-文章重复曝光，继续提升到 0.6963。sprint 特征包加入 extended rolling、候选集内 rank/ratio 和 log/interactions，把 20k NDCG@10 推到 0.6982；50k + 5000 cap 的最强单 CatBoost 到 0.7324。内容相似度和 click prior 有补充价值，但不是主力；embedding cosine 这版没有带来提升。整体看，新闻推荐里最关键的是时效性、趋势、候选集相对优势和用户兴趣交叉。
