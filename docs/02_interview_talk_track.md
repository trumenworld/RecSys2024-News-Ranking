# 面试讲法和问答

这份文档是面试前复习用的。重点不是背数值，而是把项目讲成一条合理的工程迭代路线。

## 1. 简历项目描述

可以这样写：

```text
RecSys 2024 新闻 CTR/排序项目：
基于 EB-NeRD 新闻推荐数据集，复现 FuxiCTR DIN baseline，并参考 FeatureSalad/高分方案构建 candidate-level 排序框架。使用 CatBoostRanker 以 impression_id 为 query group 建模，设计新闻新鲜度、曝光热度、多时间窗 rolling trend、用户-文章重复曝光、候选集内 rank/ratio、热度-兴趣交互等特征；进一步实现 candidate-set Transformer reranker 建模同一曝光内候选交互，并通过 z-score blending 融合树模型和神经模型。最终在 50k/10k 本地验证集上取得 AUC 0.8767、avgAUC 0.8491、MRR 0.6628、NDCG@10 0.7424。
```

如果想更短：

```text
复现并改进 RecSys 2024 EB-NeRD 新闻推荐 CTR baseline，构建 CatBoostRanker + candidate-set Transformer 组内排序框架，通过趋势特征、候选集相对特征和模型融合将本地 NDCG@10 提升至 0.7424。
```

## 2. 面试开场 1 分钟

可以这样说：

> 这个项目是 RecSys 2024 EB-NeRD 新闻推荐任务，目标是在一次曝光的一组候选新闻里，把用户会点击的新闻排到更靠前。  
> 我先跑通了官方 FuxiCTR DIN baseline，理解了 impression_id 分组评估、avgAUC、MRR、NDCG 等指标。然后参考 FeatureSalad 和高分方案，把原始行为日志展开成 candidate-level 表格样本，用 CatBoostRanker 做组内排序。  
> 改进重点不是单纯调参，而是围绕新闻推荐的业务机制做特征工程：新闻新鲜度、文章曝光热度、多时间窗 rolling trend、用户-文章重复曝光、候选集内相对 rank/ratio，以及热度和用户兴趣交互。随后我实现了一个 candidate-set Transformer reranker，让模型在同一次曝光内显式建模候选新闻之间的交互。最终通过 CatBoost ensemble 和 Transformer checkpoint 的 z-score blending，在固定 50k/10k 本地验证集上取得 NDCG@10 0.7424。

## 3. 项目亮点

亮点 1：从 DIN baseline 到树模型排序框架。

```text
我不是只跑 baseline，而是分析了新闻冷启动问题：新文章多，article_id embedding 学不充分，所以引入更适合结构化统计特征的 CatBoostRanker。
```

亮点 2：指标理解正确。

```text
普通 AUC 是全局二分类排序能力，但新闻推荐更关心同一次曝光候选集内部的排序。所以我主要看 avgAUC、MRR、NDCG@5、NDCG@10。
```

亮点 3：特征工程有业务动机。

```text
新闻点击强依赖新鲜度和趋势，所以多时间窗曝光/阅读趋势是最大增益来源。用户-文章重复曝光特征捕捉了用户是否反复见过同一篇候选新闻。候选集内 rank/ratio 特征则刻画了当前候选列表里的相对优势。
```

亮点 4：有正结果也有负结果。

```text
category trend、history-interest、contrastive embedding 简单相似度都做过验证，但没有进入最终 best。这说明实验不是盲目堆特征，而是有对照和筛选。
```

亮点 5：做了融合并能解释互补性。

```text
简单 CatBoost ensemble 提升有限，因为几个模型高度相关；加入 Transformer 后提升更明显，因为树模型擅长吃手工趋势/热度特征，而 Transformer 补充了同一候选集内的交互建模。
```

## 4. 最终指标怎么讲

最终本地 best：

```text
AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

如果被问为什么 AUC 不是最高：

> Transformer 单模型的 global AUC 很强，但 top-k 指标不如最强 CatBoost ensemble；最终融合同时提升了 avgAUC、MRR、NDCG@5、NDCG@10。这个任务本质是组内排序和 top-k 推荐，所以我把 NDCG@10/MRR 更好的融合模型作为主结果。

## 5. 为什么我们的结果和论文/leaderboard 还有差距

不要说“我们差很多所以不行”，要这样解释：

```text
1. 我们用的是固定本地采样验证集，50k train impressions / 10k valid impressions，不是全量 large 训练。
2. 官方 leaderboard 是 hidden test，不能直接和本地采样验证硬比。
3. 第一名/高分方案通常用了更多特征、更大数据、LightGBM + CatBoost + 神经模型融合、多折 OOF stacking。
4. 我们复现的是高分方案中最核心、最适合简历项目讲清楚的特征工程和 ranker 路线，不是完整复刻第一名工业级 pipeline。
```

一句话：

> 我复现了高分方案的主要思想和可解释特征工程路线，但没有完整复刻第一名的大规模多模型 ensemble 系统。

## 6. 常见追问

### Q1：impression_id 是什么？

`impression_id` 是一次曝光候选集。一个用户打开页面时看到 5 篇新闻，这 5 篇候选新闻属于同一个 `impression_id`。模型要在这 5 篇里把用户点击的排前面。

### Q2：为什么要按 impression_id 分组？

因为推荐系统线上排序发生在一次候选集内部，不是从全站所有文章里做全局二分类。按 `impression_id` 分组评估，更符合真实推荐列表排序。

### Q3：CatBoostRanker 是预测点击概率吗？

严格说不是。CatBoostRanker 输出 ranking score，用来组内排序。可以对 score 做 sigmoid 得到一个近似概率，但不应过度解释 logloss。主要看 avgAUC、MRR、NDCG。

### Q4：DIN 为什么不如树模型？

DIN 的 target-aware attention 很适合行为序列建模，但新闻场景新文章多，article_id embedding 很容易冷启动。树模型可以直接利用新鲜度、热度、候选位置、历史类别偏好等结构化统计特征，所以在这个任务里很强。

### Q5：最有效的特征是什么？

趋势和热度类特征最有效：

```text
article_hour_inview_user_count
article_roll_count_past_2h_ratio_in_impression
article_roll_count_past_future_6h
pageview_inview_ratio
user_article_roll_count_past_all_rank_desc_in_impression
```

还有一个关键交互：

```text
popularity_x_hist_category_ratio
```

它表示“文章热度”和“用户历史类别兴趣”的结合。

### Q6：为什么 category trend 没提升？

因为类别粒度太粗。文章级趋势已经捕捉了更细的热度变化，用户历史类别匹配也已经覆盖了类别偏好。再加 broad category 聚合可能引入噪声，所以在 20k 筛选里没有进入最终方案。

### Q7：为什么 embedding 相似度没明显提升？

我们做的是简单的“用户历史平均 embedding vs 候选文章 embedding”相似度，表达能力有限。更强的 embedding 分支可能需要 item-KNN、多兴趣聚合、时间加权或神经模型输出作为 stacking 特征。

### Q8：融合为什么一开始提升小，后来又变明显？

纯 CatBoost 融合提升小，是因为训练数据相同、特征高度重叠、预测相关性强。加入 Transformer 后提升变明显，因为它用 listwise 目标建模同一曝光内的候选交互，和树模型的手工趋势/热度特征形成互补。真正更完整的 ensemble 还可以继续加入 LightGBM、OOF stacking 和更多神经分支。

### Q9：如果继续做，你会做什么？

优先级：

```text
1. 全量 large 数据训练，验证指标是否稳定提升
2. 加 LightGBM Ranker，与 CatBoost 做模型差异化融合
3. 做 K-fold OOF stacking，降低融合过拟合
4. 把 DIN/NRMS/Transformer 的预测分数作为二阶段特征
5. 构造更强 item2item / embedding retrieval 特征
```

## 7. 你需要真正理解的 5 个点

面试前重点吃透：

```text
1. 为什么这是组内排序，不是普通二分类
2. avgAUC / MRR / NDCG@10 分别表示什么
3. 为什么新闻推荐特别依赖新鲜度和趋势特征
4. 为什么 CatBoostRanker 在冷启动新闻场景里有效
5. 为什么 ensemble 提升有限，但仍然能改善 top-k 排序
```

能把这 5 点讲明白，这个项目就不是“跑了个 baseline”，而是一个完整的推荐排序项目。
