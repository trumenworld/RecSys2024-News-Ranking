# =========================================================================
# Demo-data preprocessing for the EB-NeRD demo bundle.
#
# The original prepare_data_v1.py targets the challenge layout used by the
# large baseline. The public demo zip places articles.parquet at data/ and has
# only train/validation splits, so this script writes CSV files for a small
# validation-only baseline run.
# =========================================================================

import gc
import os
from pandas.core.common import flatten

import polars as pl


train_path = "./train/"
dev_path = "./validation/"
articles_path = "./articles.parquet"
dataset_version = "Ebnerd_demo_x1"
MAX_SEQ_LEN = 50


def map_elements(expr, func, return_dtype=None):
    return expr.map_elements(func, return_dtype=return_dtype)


def to_py_list(value):
    if value is None:
        return []
    if hasattr(value, "to_list"):
        return value.to_list()
    return list(value)


def map_feat_id_func(df, column, seq_feat=False):
    feat_set = set(flatten(to_py_list(v) for v in df[column].to_list()))
    feat_set.discard(None)
    feat_set.discard("")
    map_dict = dict(zip(list(feat_set), range(1, 1 + len(feat_set))))
    if seq_feat:
        return df.with_columns(
            map_elements(pl.col(column), lambda x: [map_dict.get(i, 0) for i in to_py_list(x)]).alias(column)
        )
    return df.with_columns(
        map_elements(pl.col(column), lambda x: map_dict.get(x, 0), return_dtype=pl.Int64).cast(str).alias(column)
    )


def tokenize_seq(df, column, map_feat_id=True, max_seq_length=5, sep="^"):
    df = df.with_columns(
        map_elements(pl.col(column), lambda x: to_py_list(x)[-max_seq_length:]).alias(column)
    )
    if map_feat_id:
        df = map_feat_id_func(df, column, seq_feat=True)
    return df.with_columns(
        map_elements(pl.col(column), lambda x: sep.join(str(i) for i in to_py_list(x)), return_dtype=pl.String).alias(column)
    )


def load_news():
    print("Preprocess news info...")
    news = pl.scan_parquet(articles_path).unique(subset=["article_id"]).fill_null("")
    news = news.select(
        [
            "article_id",
            "published_time",
            "last_modified_time",
            "premium",
            "article_type",
            "ner_clusters",
            "topics",
            "category",
            "subcategory",
            "total_inviews",
            "total_pageviews",
            "total_read_time",
            "sentiment_score",
            "sentiment_label",
        ]
    )
    news = news.with_columns(
        subcat1=map_elements(
            pl.col("subcategory"),
            lambda x: str(x[0]) if x is not None and len(x) > 0 else "",
            return_dtype=pl.String,
        )
    ).collect()

    news2cat = dict(zip(news["article_id"].cast(str), news["category"].cast(str)))
    news2subcat = dict(zip(news["article_id"].cast(str), news["subcat1"].cast(str)))

    news = tokenize_seq(news, "ner_clusters", map_feat_id=True)
    news = tokenize_seq(news, "topics", map_feat_id=True)
    news = tokenize_seq(news, "subcategory", map_feat_id=False)
    news = map_feat_id_func(news, "sentiment_label")
    news = map_feat_id_func(news, "article_type")

    news2sentiment = dict(zip(news["article_id"].cast(str), news["sentiment_label"]))
    news2type = dict(zip(news["article_id"].cast(str), news["article_type"]))
    return news, news2cat, news2subcat, news2sentiment, news2type


news, news2cat, news2subcat, news2sentiment, news2type = load_news()

print("Save news info...")
os.makedirs(dataset_version, exist_ok=True)
with open(f"./{dataset_version}/news_info.jsonl", "w", encoding="utf-8") as f:
    f.write(news.write_json(row_oriented=True, pretty=True))


def duration_days(left, right):
    return (left - right).dt.total_days().cast(pl.Int32)


def duration_hours(left, right):
    return (left - right).dt.total_hours().cast(pl.Int32)


def join_data(data_path, output_name):
    history_file = os.path.join(data_path, "history.parquet")
    history_df = pl.scan_parquet(history_file)
    history_df = history_df.rename(
        {
            "article_id_fixed": "hist_id",
            "read_time_fixed": "hist_read_time",
            "impression_time_fixed": "hist_time",
            "scroll_percentage_fixed": "hist_scroll_percent",
        }
    )
    history_df = tokenize_seq(history_df, "hist_id", map_feat_id=False, max_seq_length=MAX_SEQ_LEN)
    history_df = history_df.select(["user_id", "hist_id"])
    history_df = history_df.with_columns(
        map_elements(
            pl.col("hist_id"),
            lambda x: "^".join([news2cat.get(i, "") for i in (x or "").split("^") if i != ""]),
            return_dtype=pl.String,
        ).alias("hist_cat"),
        map_elements(
            pl.col("hist_id"),
            lambda x: "^".join([news2subcat.get(i, "") for i in (x or "").split("^") if i != ""]),
            return_dtype=pl.String,
        ).alias("hist_subcat1"),
        map_elements(
            pl.col("hist_id"),
            lambda x: "^".join([news2sentiment.get(i, "") for i in (x or "").split("^") if i != ""]),
            return_dtype=pl.String,
        ).alias("hist_sentiment"),
        map_elements(
            pl.col("hist_id"),
            lambda x: "^".join([news2type.get(i, "") for i in (x or "").split("^") if i != ""]),
            return_dtype=pl.String,
        ).alias("hist_type"),
    ).collect()

    behavior_file = os.path.join(data_path, "behaviors.parquet")
    sample_df = pl.scan_parquet(behavior_file)
    sample_df = (
        sample_df.rename({"article_id": "trigger_id"})
        .rename({"article_ids_inview": "article_id"})
        .explode("article_id")
        .with_columns(click=pl.col("article_id").is_in(pl.col("article_ids_clicked")).cast(pl.Int8))
        .drop(["article_ids_clicked"])
    )
    sample_df = (
        sample_df.collect()
        .join(news, on="article_id", how="left")
        .join(history_df, on="user_id", how="left")
        .with_columns(
            publish_days=duration_days(pl.col("impression_time"), pl.col("published_time")),
            publish_hours=duration_hours(pl.col("impression_time"), pl.col("published_time")),
            impression_hour=pl.col("impression_time").dt.hour().cast(pl.Int32),
            impression_weekday=pl.col("impression_time").dt.weekday().cast(pl.Int32),
        )
        .with_columns(
            pl.col("publish_days").clip_max(3).alias("pulish_3day"),
            pl.col("publish_days").clip_max(7).alias("pulish_7day"),
            pl.col("publish_days").clip_max(30),
            pl.col("publish_hours").clip_max(24),
        )
        .drop(["impression_time", "published_time", "last_modified_time"])
        .fill_null("")
    )
    print(output_name, sample_df.shape)
    sample_df.write_csv(f"./{dataset_version}/{output_name}.csv")
    return sample_df


print("Preprocess behavior data...")
train_df = join_data(train_path, "train")
print(train_df.head())
del train_df

valid_df = join_data(dev_path, "valid")
print(valid_df.head())
del valid_df
gc.collect()

print("All done.")
