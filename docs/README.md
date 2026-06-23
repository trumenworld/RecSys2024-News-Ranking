# 项目复习入口

建议按这个顺序看：

1. [03_project_understanding_summary.md](03_project_understanding_summary.md)  
   先补项目理解：任务是什么、DIN 为什么做、为什么转 CatBoost、Transformer 和融合到底贡献了什么。

2. [00_project_reading_guide.md](00_project_reading_guide.md)  
   先建立项目全局地图，知道数据、模型、指标和最终结果。

3. [01_technical_route.md](01_technical_route.md)  
   看代码主线：数据怎么展开、特征怎么构造、CatBoostRanker 怎么训练、融合怎么做。

4. [02_interview_talk_track.md](02_interview_talk_track.md)  
   准备简历描述、1 分钟项目介绍、常见追问。

5. [../reports/catboost_local_benchmark.md](../reports/catboost_local_benchmark.md)  
   查看最新实验指标排行榜。

6. [../experiments.md](../experiments.md)  
   查看完整实验过程和正负结果。

当前主结果：

```text
Model: CatBoost top3 z-score blend + two Transformer checkpoints
Train impressions: 50,000
Valid impressions: 10,000

AUC      0.876741
avgAUC   0.849084
MRR      0.662810
NDCG@5   0.727266
NDCG@10  0.742449
```

一句话主线：

```text
DIN baseline -> CatBoostRanker -> trend features -> rolling windows
-> user-article trend -> impression context rank/ratio -> z-score blend
-> candidate-set Transformer reranker -> CatBoost + Transformer blend
```

本地运行备注：

```text
这个项目已经按本地 GPU 路线跑通过。CatBoost 使用 config/catboost_ranker_gpu_5000.json
里的 task_type=GPU, devices=0；Transformer 脚本会在可用时自动使用 torch cuda，并启用 AMP。
```
