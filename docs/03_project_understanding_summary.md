# 项目理解版总结

这份文档不是实验流水账，而是帮你把这个项目真正讲明白。你可以把它当作面试前的主复习稿。

## 1. 这个项目到底在做什么

这是一个新闻推荐排序项目，数据来自 RecSys Challenge 2024 的 EB-NeRD。一次样本不是“用户是否点击某一篇新闻”这么简单，而是：

```text
一个用户在一次页面曝光里看到了若干篇候选新闻，
模型要把用户会点击的那篇或那几篇排到更靠前。
```

所以这个项目的核心不是普通二分类，而是 **impression 内部的组内排序**。

原始数据大概长这样：

```text
impression_id
user_id
article_ids_inview   = 当前曝光里的候选新闻列表
article_ids_clicked  = 用户实际点击的新闻
history              = 用户历史点击序列
articles             = 新闻内容、类别、发布时间、热度等信息
```

我们做的第一步，是把一条曝光拆成多行 candidate-level 样本：

```text
impression_id | user_id | candidate_article | target
----------------------------------------------------
1001          | 123     | 11                | 0
1001          | 123     | 12                | 1
1001          | 123     | 13                | 0
```

之后模型的目标就是：在同一个 `impression_id` 内，把 `target=1` 的候选新闻排到前面。

## 2. 为什么你先做 DIN

DIN 是原始 FuxiCTR baseline 的核心模型。它最重要的思想是 **target-aware attention**。

普通用户兴趣建模可能会把用户历史简单平均，但 DIN 不是这样。DIN 会拿“当前候选新闻”去和“用户历史点击序列”做 attention：

```text
候选新闻 embedding
  去匹配
用户历史新闻 embedding 序列
  得到
针对当前候选新闻的用户兴趣表示
```

这解决的是一个很自然的问题：同一个用户可能既看体育也看财经，如果当前候选新闻是体育新闻，模型就应该更多关注历史里的体育点击；如果当前候选是财经新闻，就应该关注财经历史。

所以 DIN 的优点是：它能动态建模“候选 item 和用户历史兴趣之间的相关性”。

但新闻推荐有一个明显问题：新闻生命周期短，新文章很多，单个 `article_id` 的历史样本可能很少。DIN 很依赖 embedding 学习，如果新文章曝光不够，纯 ID embedding 很容易冷启动。因此后面转向 CatBoostRanker，并不是 DIN 没价值，而是树模型更适合吃这类新闻场景里的结构化统计特征。

## 3. 为什么转向 CatBoostRanker

新闻点击往往强依赖这些因素：

```text
这篇新闻是不是新？
最近是不是突然变热？
在当前候选列表里相对其他新闻是不是更强？
用户历史上是不是喜欢这个类别？
这个用户是不是反复见过这篇新闻？
```

这些问题都可以被做成结构化特征，而 CatBoostRanker 很擅长利用这类表格特征。

这里用的是：

```text
model = CatBoostRanker
loss_function = YetiRank
group_id = impression_id
eval_metric = NDCG@10
```

这点非常关键：`group_id = impression_id` 表示模型训练时知道哪些候选新闻属于同一次曝光。它不是把所有候选混在一起做全局点击概率，而是在学习组内排序。

## 4. CatBoost 特征工程主线

你可以把特征分成几类来理解。

第一类是新闻本身：

```text
category
subcategory
premium
article_type
title_len
body_len
sentiment_score
```

它们回答“这篇文章是什么”。

第二类是新鲜度：

```text
article_age_hours
article_age_days
is_fresh_3h
is_fresh_24h
is_fresh_7d
```

新闻推荐里新鲜度非常重要。很多新闻不是长期稳定 item，而是短时间爆发。

第三类是用户历史兴趣：

```text
hist_len
hist_top_category
hist_last_category
hist_top_category_match
hist_last_category_match
hist_same_category_ratio
topics_history_jaccard
subcategory_history_jaccard
```

它们回答“这篇候选新闻和用户历史兴趣是否匹配”。

第四类是曝光和热度趋势，也是最大增益来源：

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

这些特征回答“这篇文章最近是不是越来越热”。

第五类是用户-文章重复曝光：

```text
user_article_inview_count
user_article_read_time_sum
user_article_roll_count_past_all
```

它们回答“这个用户是不是已经多次见过或读过这篇文章”。这在新闻推荐里有用，因为重复曝光可能代表用户对同一内容已经产生过兴趣，也可能代表需要排序时谨慎处理。

第六类是候选集内相对特征：

```text
*_rank_desc_context
*_rank_asc_context
*_ratio_context
```

这类特征非常符合组内排序：不是只问“这篇文章热不热”，而是问“在当前这组候选新闻里，它是不是相对更热、更新、更匹配用户”。

## 5. 实验是怎么一步步变强的

你不需要背所有实验，但要理解几个关键跳跃。

基础 CatBoost 从 50k/10k 开始：

```text
base CatBoost:
NDCG@10 0.618212
```

加入 in-view trend 后大幅提升：

```text
+ in-view trend:
NDCG@10 0.695802
```

这说明新闻曝光/热度趋势是核心信号。

再加入 rolling trend、多窗口趋势和用户-文章趋势：

```text
+ rolling trend:
NDCG@10 0.725689

+ user-article trend:
NDCG@10 0.728525
```

然后加入 sprint package，包括更多 rolling windows、候选集 rank/ratio、log/interactions：

```text
+ sprint package:
NDCG@10 0.732364
```

纯 CatBoost top3 z-score 融合：

```text
CatBoost top3 blend:
AUC      0.850883
avgAUC   0.840771
MRR      0.651414
NDCG@10  0.732913
```

最后加入 Transformer checkpoint 融合：

```text
CatBoost + Transformer blend:
AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@10  0.742449
```

这条曲线说明：最大收益来自趋势特征，最后的额外收益来自模型多样性。

## 6. Transformer 在这里做了什么

这里的 Transformer 不是完整复刻第一名的所有神经网络 pipeline，而是一个轻量 candidate-set Transformer reranker。

它复用 CatBoost 的 candidate-level parquet 特征，把同一个 `impression_id` 下的候选新闻组成一个序列：

```text
impression 1001:
[candidate 11, candidate 12, candidate 13, ...]
```

然后：

```text
数值特征标准化
类别特征 embedding
拼到同一个 hidden space
TransformerEncoder 在候选集合内部建模交互
对每个候选输出 ranking score
```

训练目标是 listwise softmax loss，再加一个小的 BCE auxiliary loss。

它的意义是：CatBoost 很擅长吃手工统计特征，但它不会像 Transformer 那样显式地把同一组候选放在一起做交互建模。Transformer 单模型的 top-k 指标不如最强 CatBoost ensemble，但它的分数分布和 CatBoost 不同，所以融合后提升明显。

最终融合权重是：

```text
oldbest CatBoost ensemble                         0.57
Transformer 5-epoch checkpoint                    0.01
Transformer 10-epoch checkpoint                   0.42
```

这说明最终提升不是“多跑了一个类似模型”，而是模型之间真的有互补性。

## 7. 怎么解释指标

不要只说 AUC。这个项目里更应该看：

```text
avgAUC
MRR
NDCG@5
NDCG@10
```

`AUC` 是全局点击/未点击排序能力。

`avgAUC` 是先在每个 `impression_id` 内算 AUC，再平均，更贴近推荐排序。

`MRR` 看第一个点击新闻排在第几位。点击越靠前，MRR 越高。

`NDCG@5 / NDCG@10` 看前 5 / 前 10 的排序质量，是新闻推荐 top-k 排序里更关键的指标。

`logloss` 对 CatBoostRanker 只能作为参考，因为 ranker 输出的是 ranking score，不是严格校准的点击概率。

## 8. 负结果也要会讲

这个项目不是盲目堆特征，也做过一些没有进入最终方案的方向：

```text
category/subcategory trend 没有提升
history-interest 增强很接近，但没超过 user-trend baseline
contrastive embedding 简单均值相似度没有超过 trend-only
click priors 提高 global AUC，但没有提升最终 50k top-k ensemble
```

这些负结果的解释是：

```text
类别趋势太粗，文章级趋势已经捕捉了更细的变化。
简单历史兴趣增强和简单 embedding 平均表达能力有限。
click priors 更像全局流行度信号，帮助概率区分，但组内 top-k 往往由新鲜度、短期趋势和用户上下文决定。
```

这反而是加分点：说明你理解实验筛选，而不是只会堆东西。

## 9. 和官方高分方案的关系

官方高分方案的方向大体是：

```text
大量特征工程
GBDT 模型，比如 CatBoost / LightGBM
Transformer 或其他神经模型
多模型融合 / stacking
更大规模训练和更复杂 pipeline
```

你的项目复现了其中最适合简历讲清楚的核心部分：

```text
candidate-level ranking
CatBoostRanker group ranking
趋势/新鲜度/候选集上下文特征
first-place-style recent in-view / transition / click prior 特征
candidate-set Transformer reranker
CatBoost + Transformer 融合
```

没有完整复刻的部分：

```text
全量 large 训练
LightGBM branch
多折 OOF stacking
pseudo-label training
完整 submission pipeline
```

面试时不要把本地 validation 分数和 hidden leaderboard 硬比。正确说法是：

```text
我使用固定 50k/10k 本地验证集做模型对比，主要目的是复现和理解高分方案的排序建模、特征工程和融合思想。
```

## 10. 你应该怎么讲这个项目

一分钟版本：

```text
这个项目是 RecSys 2024 EB-NeRD 新闻推荐排序任务，目标是在一次曝光的一组候选新闻里把用户会点击的新闻排到前面。我先复现了 FuxiCTR DIN baseline，理解了 target-aware attention 和 impression-level 评估；之后考虑到新闻冷启动和强时效性，把原始日志展开成 candidate-level 排序样本，用 CatBoostRanker 以 impression_id 为 group 做组内排序。

主要改进来自特征工程：新闻新鲜度、多时间窗曝光/阅读趋势、用户-文章重复曝光、用户历史类别匹配，以及候选集内 rank/ratio 特征。纯 CatBoost ensemble 在 50k/10k 本地验证集上达到 NDCG@10 0.7329。最后我又实现了 candidate-set Transformer reranker，让模型建模同一曝光内候选之间的交互，并和 CatBoost ensemble 做 z-score 融合，最终 NDCG@10 到 0.7424。
```

如果只写简历，可以写：

```text
RecSys 2024 EB-NeRD 新闻推荐排序项目：复现 FuxiCTR DIN baseline，构建 candidate-level CatBoostRanker 组内排序框架，设计新闻新鲜度、多时间窗热度趋势、用户-文章重复曝光、候选集内 rank/ratio 等特征；进一步实现 candidate-set Transformer reranker，并通过 z-score blending 融合树模型和神经模型。在 50k/10k 固定本地验证集上取得 AUC 0.8767、avgAUC 0.8491、MRR 0.6628、NDCG@10 0.7424。
```

## 11. 你需要真正吃透的 6 个问题

面试前重点把这几个问题讲熟：

```text
1. 为什么这个任务是组内排序，不是普通二分类？
2. DIN 的 target-aware attention 到底解决什么问题？
3. 为什么新闻推荐里 CatBoostRanker 会比纯 ID embedding 更有优势？
4. 为什么趋势/新鲜度特征带来最大提升？
5. 为什么 Transformer 单模型不是最强，但融合后有效？
6. 为什么本地 validation 不能和官方 hidden leaderboard 直接硬比？
```

把这 6 个问题讲清楚，这个项目就从“Codex 替我跑了很多实验”变成“我理解了一套推荐系统排序 pipeline”。

