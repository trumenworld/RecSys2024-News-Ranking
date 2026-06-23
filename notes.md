# RecSys 2024 CTR 项目笔记

## 1. 项目背景

本项目基于 RecSys 2024 Challenge 的新闻点击率预测任务。目标是在一次曝光中，根据用户历史点击、会话信息、用户属性和候选新闻特征，预测用户更可能点击哪篇新闻。

当前 baseline 来自 `reczoo/RecSys2024_CTR_Challenge`，基于 FuxiCTR 实现 DIN 模型。README 中给出的参考结果：

- validation avgAUC: 0.7113
- test AUC: 0.7154

注意：这里是新闻 CTR / 新闻推荐排序任务，不是纯广告 CTR，但建模范式和搜广推中的 CTR 预估非常接近。

## 2. 当前初始化状态

已完成：

- 已下载并解压 baseline 代码到本地：
  `C:\Users\王冠程\Documents\Codex\2026-05-13\https-github-com-reczoo-recsys2024-ctr\RecSys2024_CTR_Challenge`
- 已阅读 README、训练配置、数据预处理脚本和提交脚本。

当前未完成：

- 本机终端暂时找不到 `conda`、`python`、`py` 命令。
- 还没有下载 Ebnerd 数据集。
- 因为缺少 Python 环境和数据，暂时无法训练出本地 AUC / LogLoss。

## 3. 数据理解

原始数据需要放在：

```text
RecSys2024_CTR_Challenge/data/Ebnerd/
```

README 期望的数据结构：

```text
data/Ebnerd/
  train/
    history.parquet
    articles.parquet
    behaviors.parquet
  validation/
    history.parquet
    behaviors.parquet
  test/
    history.parquet
    articles.parquet
    behaviors.parquet
  image_embeddings.parquet
  contrastive_vector.parquet
  prepare_data_v1.py
```

预处理后会生成：

```text
data/Ebnerd_large_x1/
  train.csv
  valid.csv
  test.csv
  image_emb_dim64.npz
  contrast_emb_dim64.npz
```

README 提醒完整数据预处理可能需要约 1T 磁盘空间。官方 baseline 实验环境是 P100 GPU、16G 显存、750G RAM。

## 4. Baseline 特征

配置文件：

```text
config/DIN_ebnerd_large_x1_tuner_config_01.yaml
```

主要特征包括：

- 用户与上下文：`user_id`、`device_type`、`is_sso_user`、`gender`、`postcode`、`age`、`is_subscriber`
- 候选新闻：`article_id`、`premium`、`article_type`、`category`、`subcategory`、`sentiment_label`
- 用户历史序列：`hist_id`、`hist_cat`、`hist_subcat1`、`hist_sentiment`、`hist_type`
- 时间特征：`publish_days`、`publish_hours`、`impression_hour`、`impression_weekday`
- 预训练向量：`image_emb_dim64.npz`、`contrast_emb_dim64.npz`

当前有些数值特征在 baseline 中是关闭的：

- `total_inviews`
- `total_pageviews`
- `total_read_time`
- `sentiment_score`

后续做特征消融时，这些可以作为轻量改进方向。

## 5. 环境安装命令

如果本地已经安装 Anaconda / Miniconda，推荐在 VSCode 终端执行：

```bash
conda create -n recsys2024 python=3.9 -y
conda activate recsys2024
cd RecSys2024_CTR_Challenge
pip install -r requirements.txt
```

README 指定关键依赖：

```text
torch==1.10.2+cu113
fuxictr==2.2.3
```

`requirements.txt` 当前内容：

```text
fuxictr==2.2.3
keras_preprocessing
PyYAML
pandas
scikit-learn
numpy
h5py
tqdm
pyarrow
polars<1.0.0
```

## 6. 数据预处理命令

下载数据后，把原始 parquet 文件放到 `data/Ebnerd/`，然后执行：

```bash
cd data/Ebnerd
python prepare_data_v1.py
```

注意：仓库里的预处理脚本实际位于：

```text
data/prepare_data_v1.py
```

README 期望它被放进 `data/Ebnerd/` 后运行。

## 7. 训练 baseline

在项目根目录执行：

```bash
python run_param_tuner.py --config config/DIN_ebnerd_large_x1_tuner_config_01.yaml --gpu 0
```

如果没有 GPU，可以先尝试：

```bash
python run_param_tuner.py --config config/DIN_ebnerd_large_x1_tuner_config_01.yaml --gpu -1
```

但完整数据在 CPU 上大概率很慢，不建议作为主方案。

## 8. 预测与提交

训练完成后，从日志或结果 csv 中找到 `experiment_id`，再执行：

```bash
python submit.py --config config/DIN_ebnerd_large_x1_tuner_config_01 --expid <experiment_id> --gpu 0
```

输出会生成：

```text
submit/predictions.txt
submit/<experiment_id>.zip
```

## 9. 下一步目标

先不要改模型。下一步只做三件事：

1. 在 VSCode 终端确认 `conda` 可用。
2. 创建 `recsys2024` 环境并安装依赖。
3. 下载 Ebnerd 数据，先跑通 `prepare_data_v1.py`。

等预处理完成后，再训练 DIN baseline，记录本地复现的 avgAUC / LogLoss。
