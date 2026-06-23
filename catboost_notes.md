# CatBoost / FeatureSalad 复现笔记

## 1. 为什么看 FeatureSalad

Polimi 队伍就是 FeatureSalad，是 RecSys Challenge 2024 的 best academic team。它不是总榜第一，但方案非常适合复现和讲项目，因为它的主线清楚：

```text
原始 EB-NeRD parquet
  -> candidate-level 表格特征
  -> CatBoost / LightGBM Ranker
  -> 按 impression_id 做组内排序
  -> AUC / avgAUC / MRR / NDCG
```

相比第一名仓库，FeatureSalad 更适合做第一步，因为它把问题拆成了可解释的特征工程和树模型排序。

## 2. 我们现在复现了什么

新增脚本：

```text
tools/build_catboost_dataset.py
tools/train_catboost_ranker.py
config/catboost_ranker_local.json
```

当前本地 5k 小实验：

```text
train impressions: 5,000
valid impressions: 1,000
train candidate rows: 54,527
valid candidate rows: 11,680
```

结果：

```text
AUC: 0.677537
avgAUC: 0.711460
MRR: 0.471614
NDCG@5: 0.530225
NDCG@10: 0.584805
```

扩大到 20k/5k 后，使用本地 RTX 4060 Laptop GPU 训练：

```text
train impressions: 20,000
valid impressions: 5,000
train candidate rows: 219,836
valid candidate rows: 57,011

AUC: 0.698952
avgAUC: 0.732871
MRR: 0.507605
NDCG@5: 0.570781
NDCG@10: 0.608985
```

去掉 future popularity 特征后的 20k/5k 结果：

```text
AUC: 0.698508
avgAUC: 0.726265
MRR: 0.497297
NDCG@5: 0.561934
NDCG@10: 0.602436
```

结论：future popularity 特征有提升，但当前轻量版里最强的仍然是新闻新鲜度、候选集规模、用户历史类别匹配。

继续扩大到 50k/10k 后：

```text
train impressions: 50,000
valid impressions: 10,000
train candidate rows: 550,966
valid candidate rows: 112,096

AUC: 0.703636
avgAUC: 0.745213
MRR: 0.515566
NDCG@5: 0.580761
NDCG@10: 0.618212
```

规模趋势：

```text
5k/1k    avgAUC: 0.711460, NDCG@10: 0.584805
20k/5k   avgAUC: 0.732871, NDCG@10: 0.608985
50k/10k  avgAUC: 0.745213, NDCG@10: 0.618212
```

这个趋势说明：当前模型离官方高分远，主要不是 CatBoost 方向错了，而是数据规模、特征工程和模型融合还没有达到官方方案的复杂度。

## 2.1 官方 testset 规模

本地 `ebnerd_testset` 的规模是：

```text
test impressions: 13,536,710
test candidate rows after explode: 205,925,868
max candidates per impression: 250
```

也就是说官方测试集不是几十万行，而是两亿级候选排序，并且没有公开 label，只能通过平台隐藏评估。

## 2.2 参考代码里的内容相似度特征

参考 FeatureSalad 和第一名仓库后，我们补了两类内容-历史相似度特征：

```text
1. TF-IDF similarity
   category_tfidf_sim
   subcategory_tfidf_sim
   topics_tfidf_sim
   entity_group_tfidf_sim

2. CountVectorizer + SVD similarity
   topics_count_svd_sim
   multi_count_svd_sim
```

`multi_count_svd_sim` 把候选文章的 category、subcategory、topics 拼在一起做低维语义向量，再和用户历史内容向量算 cosine similarity。这个思路来自第一名仓库里的 `c_topics_sim_count_svd` / `c_multi_sim_count_svd` 类特征。

20k/5k 对比：

```text
base:
avgAUC: 0.732871
MRR: 0.507605
NDCG@10: 0.608985

+ TF-IDF content similarity:
avgAUC: 0.737662
MRR: 0.515541
NDCG@10: 0.615803

+ TF-IDF + SVD similarity:
avgAUC: 0.739074
MRR: 0.516505
NDCG@10: 0.615997
```

这说明内容相似度特征是有效的，尤其能改善 top-k 排序质量。

注意：CatBoostRanker 输出的是排序分数，不是严格校准后的点击概率，所以主要看 `avgAUC / MRR / NDCG`，不要过度解读 logloss。

## 3. 特征是怎么构造的

每一条 `behaviors.parquet` 记录是一次曝光，其中 `article_ids_inview` 是候选新闻列表。我们把它展开成多行：

```text
1 个 impression_id + N 篇候选文章
  -> N 行训练样本
  -> clicked article target=1
  -> non-clicked candidate target=0
```

当前特征分四类：

```text
1. 曝光上下文
   impression_hour, impression_weekday, device_type, user profile

2. 候选文章特征
   category, premium, article_type, sentiment, title/body length, topics count

3. 时间/新鲜度特征
   article_age_hours, article_age_days, is_fresh_3h, is_fresh_24h, is_fresh_7d

4. 用户历史聚合特征
   hist_len, hist_read_time_mean, hist_top_category, hist_last_category,
   hist_top_category_match, hist_last_category_match
```

还保留了比赛允许使用但有争议的 future popularity 特征：

```text
total_inviews
total_pageviews
total_read_time
pageview_inview_ratio
readtime_pageview_ratio
future_popularity_score
```

后面要做一组消融：保留这些特征 vs 去掉这些特征。

## 4. 为什么树模型在这个任务里强

新闻推荐有明显冷启动：很多候选新闻是新文章，历史点击很少，单纯依赖 `article_id embedding` 很难学好。

CatBoost/LightGBM 的优势是：

```text
1. 能直接吃大量手工统计特征
2. 对非线性特征交叉很强
3. 不依赖每个 article_id 都有充分训练样本
4. 对时间、新鲜度、热度、候选位置这类表格信号非常敏感
```

所以在 EB-NeRD 这种新闻 CTR / ranking 任务里，树模型经常比单一 DIN 更强。

## 5. 面试时可以怎么讲

可以这样说：

> 我先复现了 FuxiCTR 的 DIN baseline，理解了新闻推荐中按 impression_id 做组内排序评估的方式。随后我参考 FeatureSalad 的思路，把原始曝光日志展开成 candidate-level 表格样本，构造候选文章特征、用户历史聚合特征、时间新鲜度特征和文章热度特征，用 CatBoostRanker 以 impression_id 作为 query group 训练排序模型。这个实验帮助我验证了：在新闻推荐冷启动场景下，强表格特征和树模型对排序质量非常关键，尤其是文章新鲜度、热度以及用户历史类别匹配信号。

如果面试官追问为什么不用纯深度模型，可以回答：

> DIN 的优势是 target-aware attention，能根据候选文章动态激活用户历史兴趣；但它依赖 embedding 表征。如果候选新闻很新，文章 ID 的训练样本不足，仅靠 embedding 容易冷启动。树模型可以直接利用发布时间、热度、类别、文本统计和用户历史聚合特征，因此在新闻场景中很有竞争力。更完整的方案应该是树模型和 Transformer/DIN 的融合。
