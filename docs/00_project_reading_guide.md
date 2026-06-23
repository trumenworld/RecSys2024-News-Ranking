# RecSys 2024 CTR 项目阅读导览

这份文档是给你第一次系统看项目用的。不要一上来就看所有代码，先按下面顺序建立全局地图。

## 1. 这个项目一句话

基于 RecSys 2024 EB-NeRD 新闻推荐数据集，先复现 FuxiCTR DIN baseline，再参考 FeatureSalad/高分方案，把原始曝光日志转成 candidate-level 排序样本，构造新闻新鲜度、热度趋势、用户历史兴趣、候选集相对排序等特征，用 CatBoostRanker 做组内排序；随后加入 candidate-set Transformer reranker，并通过 z-score blending 融合树模型和神经模型，提升 top-k 排序指标。

当前本地 best：

```text
Dataset: EB-NeRD large local validation sample
Train impressions: 50,000
Valid impressions: 10,000
Valid candidate rows: 112,096

AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

主指标优先看 `NDCG@10 / MRR / avgAUC`，因为这是新闻推荐组内排序任务，不是普通二分类。

## 2. 推荐阅读顺序

第一遍只看这几份：

```text
docs/00_project_reading_guide.md
docs/01_technical_route.md
docs/02_interview_talk_track.md
reports/catboost_local_benchmark.md
```

第二遍再看核心代码：

```text
tools/build_catboost_dataset.py      # 特征构建主线
tools/train_catboost_ranker.py       # CatBoostRanker 训练和指标计算
tools/blend_catboost_predictions.py  # 多模型预测融合
src/DIN.py                           # 原始 FuxiCTR DIN 模型
run_expid.py                         # FuxiCTR 单实验入口
run_param_tuner.py                   # FuxiCTR 调参/训练入口
```

第三遍看实验记录：

```text
experiments.md
reports/catboost_local_benchmark.md
experiments/*/metrics.json
experiments/*/feature_importance.csv
```

本地运行备注：

```text
这个项目可以调用本地 GPU 跑。CatBoost 的 GPU 配置在
config/catboost_ranker_gpu_5000.json，使用 task_type=GPU, devices=0。
Transformer 训练脚本会自动检测 torch cuda，GPU 可用时默认走 cuda + AMP。
```

## 3. 项目目录怎么理解

```text
config/
  DIN 和 CatBoost 训练配置。

data/
  原始 EB-NeRD 数据、demo 数据、以及我们构建出的 CatBoost parquet 数据。

src/
  FuxiCTR baseline 模型代码，重点是 DIN.py。

tools/
  我们新增的工程脚本：
  - build_catboost_dataset.py
  - train_catboost_ranker.py
  - blend_catboost_predictions.py
  - summarize_catboost_experiments.py

experiments/
  每次实验的模型、验证集预测、指标、特征重要性。

reports/
  汇总后的 benchmark 表。

docs/
  给你复习和面试用的整理文档。
```

## 4. 从原始数据到模型的流程

```text
behaviors.parquet / history.parquet / articles.parquet
  -> explode article_ids_inview
  -> 每个候选文章变成一行 candidate-level 样本
  -> target = 是否在 article_ids_clicked 中
  -> 构造文章、用户、历史、时间、趋势、候选集上下文特征
  -> CatBoostRanker 以 impression_id 作为 group_id 训练
  -> 输出每个候选文章的 ranking score
  -> 在每个 impression_id 内按 score 排序
  -> 计算 avgAUC / MRR / NDCG@5 / NDCG@10
```

`impression_id` 表示一次曝光候选集。比如一个页面给用户展示了 5 篇新闻，这 5 篇新闻属于同一个 `impression_id`，而不是 5 个 `impression_id`。

## 5. 当前最终方案

强 CatBoost-only baseline 是 3 个 CatBoostRanker 的 z-score 加权融合：

```text
catboost_ranker_50k_sprint_v1_gpu_5000              weight 0.77
catboost_ranker_50k_inview_rolling_user_gpu_5000    weight 0.12
catboost_ranker_50k_inview_rolling_gpu_5000         weight 0.11
```

这一步达到：

```text
AUC      0.850883
avgAUC   0.840771
MRR      0.651414
NDCG@5   0.716662
NDCG@10  0.732913
```

最终 best 是在这个 CatBoost ensemble 上再融合两个 Transformer checkpoint：

```text
oldbest CatBoost ensemble                         weight 0.57
transformer_ranker_50k_firstplace_v2_click_priors_gpu      weight 0.01
transformer_ranker_50k_firstplace_v2_click_priors_gpu_e10  weight 0.42
```

为什么最终融合后 AUC 不是最高，但仍然作为 best？

因为融合后：

```text
avgAUC   上升
MRR      上升
NDCG@5   上升
NDCG@10  上升
```

而新闻推荐更关心组内 top-k 排序。Global AUC 略降一点可以接受。

## 6. 现在不要继续盲目做什么

不建议继续只为了 0.000x 的提升盲目堆特征。更有价值的是：

```text
1. 把项目讲清楚
2. 理解每类特征为什么有效
3. 能解释指标和实验对比
4. 能说明和第一名方案的差距
5. 准备简历描述和面试问答
```

后续真要继续提升，优先级是：

```text
1. 全量 large 数据训练
2. LightGBM Ranker + CatBoost 融合
3. 多折 OOF stacking
4. 把 Transformer/DIN/NRMS 预测作为二阶段 stacking 特征，而不只是 validation blending
5. 更强的 embedding/item2item 特征
```
