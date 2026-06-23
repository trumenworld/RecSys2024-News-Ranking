import argparse
import gc
import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


BEHAVIOR_COLUMNS = [
    "impression_id",
    "impression_time",
    "read_time",
    "scroll_percentage",
    "device_type",
    "article_ids_inview",
    "article_ids_clicked",
    "user_id",
    "is_sso_user",
    "gender",
    "postcode",
    "age",
    "is_subscriber",
    "session_id",
]

ARTICLE_COLUMNS = [
    "article_id",
    "title",
    "subtitle",
    "body",
    "published_time",
    "premium",
    "image_ids",
    "article_type",
    "ner_clusters",
    "entity_groups",
    "topics",
    "category",
    "subcategory",
    "category_str",
    "total_inviews",
    "total_pageviews",
    "total_read_time",
    "sentiment_score",
    "sentiment_label",
]

CATEGORICAL_COLUMNS = [
    "device_type",
    "is_sso_user",
    "gender",
    "postcode",
    "age",
    "is_subscriber",
    "premium",
    "article_type",
    "category",
    "subcategory_first",
    "category_str",
    "sentiment_label",
    "hist_top_category",
    "hist_last_category",
]

META_COLUMNS = [
    "impression_id",
    "article",
    "user_id",
    "impression_time",
    "published_time",
]

CONTENT_TEMP_COLUMNS = [
    "category_text",
    "subcategory_text",
    "topics_text",
    "entity_group_text",
    "subcategory_set",
    "topics_set",
    "entity_group_set",
    "hist_category_text",
    "hist_subcategory_text",
    "hist_topics_text",
    "hist_entity_group_text",
    "hist_subcategory_set",
    "hist_topics_set",
    "hist_entity_group_set",
    "hist_category_counts",
    "hist_category_read_time_sums",
    "hist_category_scroll_sums",
    "hist_category_decay_scores",
    "hist_article_last_seen_time",
    "hist_category_last_seen_time",
    "hist_last5_category_counts",
    "hist_last10_category_counts",
    "hist_last20_category_counts",
    "hist_last5_subcategory_set",
    "hist_last10_subcategory_set",
    "hist_last20_subcategory_set",
    "hist_last5_topics_set",
    "hist_last10_topics_set",
    "hist_last20_topics_set",
    "hist_last5_entity_group_set",
    "hist_last10_entity_group_set",
    "hist_last20_entity_group_set",
]

TREND_TEMP_COLUMNS = [
    "_impression_hour_bucket",
    "_impression_5min_bucket",
    "_read_time_for_trend",
    "_read_time_per_inview",
    "_event_count",
]

HISTORY_RECENCY_WINDOWS = [5, 10, 20]

BASE_ROLLING_WINDOWS = [("5min", "5m"), ("1h", "1h")]

EXTENDED_ROLLING_WINDOWS = [
    ("15min", "15m"),
    ("30min", "30m"),
    ("2h", "2h"),
    ("6h", "6h"),
    ("24h", "24h"),
]

LOG_FEATURE_COLUMNS = [
    "read_time",
    "scroll_percentage",
    "candidate_position",
    "candidate_position_rev",
    "n_candidates",
    "title_len",
    "subtitle_len",
    "body_len",
    "num_images",
    "num_topics",
    "num_ner_clusters",
    "num_subcategories",
    "total_inviews",
    "total_pageviews",
    "total_read_time",
    "pageview_inview_ratio",
    "readtime_pageview_ratio",
    "future_popularity_score",
    "article_age_hours",
    "article_age_days",
    "hist_len",
    "hist_unique_article_count",
    "hist_read_time_mean",
    "hist_read_time_sum",
    "hist_same_category_count",
    "hist_same_category_ratio",
    "subcategory_history_jaccard",
    "topics_history_jaccard",
    "entity_group_history_jaccard",
    "article_inview_count",
    "article_inview_user_count",
    "article_inview_read_time_sum",
    "article_candidate_position_mean",
    "click_article_count",
    "click_article_user_count",
    "click_article_ratio",
    "click_article_user_ratio",
    "click_category_ratio",
    "click_category_user_ratio",
    "article_hour_inview_count",
    "article_hour_read_time_sum",
    "article_5min_inview_count",
    "article_5min_read_time_sum",
    "user_article_inview_count",
    "user_article_read_time_sum",
]

IMPRESSION_CONTEXT_COLUMNS = [
    "candidate_position",
    "candidate_position_rev",
    "premium",
    "title_len",
    "subtitle_len",
    "body_len",
    "num_images",
    "num_topics",
    "num_ner_clusters",
    "num_subcategories",
    "total_inviews",
    "total_pageviews",
    "total_read_time",
    "pageview_inview_ratio",
    "readtime_pageview_ratio",
    "future_popularity_score",
    "article_age_hours",
    "article_age_days",
    "hist_has_seen_article",
    "hist_top_category_match",
    "hist_last_category_match",
    "hist_same_category_count",
    "hist_same_category_ratio",
    "subcategory_history_overlap",
    "subcategory_history_jaccard",
    "topics_history_overlap",
    "topics_history_jaccard",
    "entity_group_history_overlap",
    "entity_group_history_jaccard",
    "seen_prev_inview_1",
    "seen_prev_inview_2",
    "seen_prev_inview_5",
    "seen_prev_inview_10",
    "seen_prev_inview_20",
    "transition_prob_from_last",
    "transition_count_from_last",
    "transition_from_count",
    "transition_has_path_from_last",
    "click_article_count",
    "click_article_user_count",
    "click_article_ratio",
    "click_article_user_ratio",
    "click_article_rank",
    "click_article_user_rank",
    "click_category_ratio",
    "click_category_user_ratio",
    "click_subcategory_ratio_mean",
    "click_subcategory_ratio_max",
    "click_topics_ratio_mean",
    "click_topics_ratio_max",
    "click_entity_group_ratio_mean",
    "click_entity_group_ratio_max",
]


def read_parquet_head(path: Path, columns: list[str], max_rows: int, batch_size: int) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    batches = []
    rows = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        frame = batch.to_pandas()
        if rows + len(frame) > max_rows:
            frame = frame.iloc[: max_rows - rows]
        batches.append(frame)
        rows += len(frame)
        if rows >= max_rows:
            break
    if not batches:
        return pd.DataFrame(columns=columns)
    return pd.concat(batches, ignore_index=True)


def as_list(value):
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def safe_len(value) -> int:
    return len(as_list(value))


def first_or_missing(value):
    values = as_list(value)
    return values[0] if values else -1


def safe_float(value) -> float:
    if value is None:
        return 0.0
    try:
        if pd.isna(value):
            return 0.0
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def normalize_token(value) -> str:
    return str(value).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")


def tokens_from_list(prefix: str, value) -> list[str]:
    return [f"{prefix}_{normalize_token(v)}" for v in as_list(value) if v is not None]


def set_from_list(prefix: str, value) -> set[str]:
    return set(tokens_from_list(prefix, value))


def jaccard(left: set, right: set) -> float:
    if not isinstance(left, set) or not isinstance(right, set):
        return 0.0
    union_size = len(left | right)
    if union_size == 0:
        return 0.0
    return len(left & right) / union_size


def overlap_count(left: set, right: set) -> int:
    if not isinstance(left, set) or not isinstance(right, set):
        return 0
    return len(left & right)


def add_to_dict(values: dict, key, amount: float) -> None:
    values[key] = values.get(key, 0.0) + amount


def dict_numeric_lookup(values, key) -> float:
    if not isinstance(values, dict):
        return 0.0
    return safe_float(values.get(key, 0.0))


def hours_since_lookup(values, key, current_time) -> float:
    if not isinstance(values, dict) or key not in values:
        return -1.0
    previous_time = pd.to_datetime(values[key])
    if pd.isna(previous_time) or pd.isna(current_time):
        return -1.0
    delta_hours = (current_time - previous_time).total_seconds() / 3600.0
    return delta_hours if delta_hours >= 0 else -1.0


def explode_behaviors(behaviors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scalar_columns = [
        "impression_id",
        "impression_time",
        "read_time",
        "scroll_percentage",
        "device_type",
        "user_id",
        "is_sso_user",
        "gender",
        "postcode",
        "age",
        "is_subscriber",
        "session_id",
    ]
    for row in behaviors.itertuples(index=False):
        row_dict = row._asdict()
        candidates = as_list(row_dict["article_ids_inview"])
        clicked = set(as_list(row_dict["article_ids_clicked"]))
        n_candidates = len(candidates)
        for pos, article_id in enumerate(candidates):
            item = {col: row_dict[col] for col in scalar_columns}
            item["article"] = int(article_id)
            item["target"] = 1 if int(article_id) in clicked else 0
            item["candidate_position"] = pos
            item["candidate_position_rev"] = n_candidates - pos - 1
            item["n_candidates"] = n_candidates
            rows.append(item)
    return pd.DataFrame(rows)


def load_articles(article_path: Path, drop_future_info: bool) -> pd.DataFrame:
    articles = pq.read_table(article_path, columns=ARTICLE_COLUMNS).to_pandas()
    articles["title_len"] = articles["title"].fillna("").str.split().str.len()
    articles["subtitle_len"] = articles["subtitle"].fillna("").str.split().str.len()
    articles["body_len"] = articles["body"].fillna("").str.split().str.len()
    articles["num_images"] = articles["image_ids"].map(safe_len)
    articles["num_topics"] = articles["topics"].map(safe_len)
    articles["num_ner_clusters"] = articles["ner_clusters"].map(safe_len)
    articles["num_subcategories"] = articles["subcategory"].map(safe_len)
    articles["subcategory_first"] = articles["subcategory"].map(first_or_missing)
    articles["category_text"] = "cat_" + articles["category"].fillna(-1).astype(int).astype(str)
    articles["subcategory_set"] = articles["subcategory"].map(lambda value: set_from_list("subcat", value))
    articles["topics_set"] = articles["topics"].map(lambda value: set_from_list("topic", value))
    articles["entity_group_set"] = articles["entity_groups"].map(lambda value: set_from_list("entity", value))
    articles["subcategory_text"] = articles["subcategory_set"].map(lambda values: " ".join(sorted(values)))
    articles["topics_text"] = articles["topics_set"].map(lambda values: " ".join(sorted(values)))
    articles["entity_group_text"] = articles["entity_group_set"].map(lambda values: " ".join(sorted(values)))

    for col in ["total_inviews", "total_pageviews", "total_read_time"]:
        articles[col] = articles[col].fillna(0).astype(float)

    articles["pageview_inview_ratio"] = articles["total_pageviews"] / (articles["total_inviews"] + 1.0)
    articles["readtime_pageview_ratio"] = articles["total_read_time"] / (articles["total_pageviews"] + 1.0)
    articles["future_popularity_score"] = (
        np.log1p(articles["total_pageviews"])
        + 0.25 * np.log1p(articles["total_inviews"])
        + 0.05 * np.log1p(articles["total_read_time"])
    )

    keep_columns = [
        "article_id",
        "published_time",
        "premium",
        "article_type",
        "category",
        "subcategory_first",
        "category_str",
        "sentiment_score",
        "sentiment_label",
        "title_len",
        "subtitle_len",
        "body_len",
        "num_images",
        "num_topics",
        "num_ner_clusters",
        "num_subcategories",
        "category_text",
        "subcategory_text",
        "topics_text",
        "entity_group_text",
        "subcategory_set",
        "topics_set",
        "entity_group_set",
    ]
    if not drop_future_info:
        keep_columns += [
            "total_inviews",
            "total_pageviews",
            "total_read_time",
            "pageview_inview_ratio",
            "readtime_pageview_ratio",
            "future_popularity_score",
        ]
    return articles[keep_columns].rename(columns={"article_id": "article"})


def build_article_lookup(articles: pd.DataFrame) -> dict[int, dict]:
    lookup = {}
    columns = [
        "article",
        "category",
        "category_str",
        "category_text",
        "subcategory_text",
        "topics_text",
        "entity_group_text",
        "subcategory_set",
        "topics_set",
        "entity_group_set",
    ]
    for row in articles[columns].itertuples(index=False):
        lookup[int(row.article)] = row._asdict()
    return lookup


def iter_selected_history(history_path: Path, user_ids: set[int], batch_size: int):
    parquet = pq.ParquetFile(history_path)
    columns = [
        "user_id",
        "impression_time_fixed",
        "scroll_percentage_fixed",
        "article_id_fixed",
        "read_time_fixed",
    ]
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        frame = batch.to_pandas()
        frame = frame[frame["user_id"].isin(user_ids)]
        if not frame.empty:
            yield frame


def build_history_features(
    history_path: Path,
    user_ids: set[int],
    article_lookup: dict[int, dict],
    max_history_len: int,
    batch_size: int,
    with_history_interest: bool,
) -> pd.DataFrame:
    rows = []
    for frame in iter_selected_history(history_path, user_ids, batch_size):
        for row in frame.itertuples(index=False):
            article_ids = [int(x) for x in as_list(row.article_id_fixed)][-max_history_len:]
            read_time_values = as_list(row.read_time_fixed)[-max_history_len:]
            scroll_values = as_list(row.scroll_percentage_fixed)[-max_history_len:]
            time_values = as_list(row.impression_time_fixed)[-max_history_len:]
            read_times = pd.Series(read_time_values, dtype="float64")
            scrolls = pd.Series(scroll_values, dtype="float64")

            article_records = []
            for idx, article_id in enumerate(article_ids):
                article_info = article_lookup.get(article_id)
                if article_info is None:
                    continue
                read_time = safe_float(read_time_values[idx]) if idx < len(read_time_values) else 0.0
                scroll = safe_float(scroll_values[idx]) if idx < len(scroll_values) else 0.0
                seen_time = pd.to_datetime(time_values[idx]) if idx < len(time_values) else pd.NaT
                article_records.append(
                    {
                        "article": article_id,
                        "info": article_info,
                        "read_time": read_time,
                        "scroll": scroll,
                        "seen_time": seen_time,
                    }
                )
            article_rows = [record["info"] for record in article_records]
            categories = [record["info"]["category"] for record in article_records]
            category_counts = Counter(categories)
            category_read_time_sums = {}
            category_scroll_sums = {}
            category_decay_scores = {}
            article_last_seen_time = {}
            category_last_seen_time = {}

            subcategory_set = set()
            topics_set = set()
            entity_group_set = set()
            category_texts = []
            subcategory_texts = []
            topics_texts = []
            entity_group_texts = []
            for idx, record in enumerate(article_records):
                item = record["info"]
                category = item["category"]
                decay_weight = 0.9 ** (len(article_records) - idx - 1)
                add_to_dict(category_read_time_sums, category, record["read_time"])
                add_to_dict(category_scroll_sums, category, record["scroll"])
                add_to_dict(category_decay_scores, category, decay_weight)
                if not pd.isna(record["seen_time"]):
                    article_last_seen_time[record["article"]] = record["seen_time"]
                    category_last_seen_time[category] = record["seen_time"]
                subcategory_set |= item["subcategory_set"]
                topics_set |= item["topics_set"]
                entity_group_set |= item["entity_group_set"]
                category_texts.append(item["category_text"])
                subcategory_texts.append(item["subcategory_text"])
                topics_texts.append(item["topics_text"])
                entity_group_texts.append(item["entity_group_text"])

            top_category = Counter(categories).most_common(1)[0][0] if categories else -1
            last_category = categories[-1] if categories else -1
            row_features = {
                "user_id": int(row.user_id),
                "hist_len": len(article_ids),
                "hist_unique_article_count": len(set(article_ids)),
                "hist_read_time_mean": read_times.mean(skipna=True),
                "hist_read_time_max": read_times.max(skipna=True),
                "hist_read_time_sum": read_times.sum(skipna=True),
                "hist_scroll_mean": scrolls.mean(skipna=True),
                "hist_scroll_max": scrolls.max(skipna=True),
                "hist_top_category": top_category,
                "hist_last_category": last_category,
                "hist_recent_articles": set(article_ids),
                "hist_category_counts": dict(category_counts),
                "hist_category_text": " ".join(category_texts),
                "hist_subcategory_text": " ".join(subcategory_texts),
                "hist_topics_text": " ".join(topics_texts),
                "hist_entity_group_text": " ".join(entity_group_texts),
                "hist_subcategory_set": subcategory_set,
                "hist_topics_set": topics_set,
                "hist_entity_group_set": entity_group_set,
            }
            if with_history_interest:
                row_features.update(
                    {
                        "hist_valid_article_len": len(article_records),
                        "hist_scroll_sum": scrolls.sum(skipna=True),
                        "hist_decay_total": sum(category_decay_scores.values()),
                        "hist_category_read_time_sums": category_read_time_sums,
                        "hist_category_scroll_sums": category_scroll_sums,
                        "hist_category_decay_scores": category_decay_scores,
                        "hist_article_last_seen_time": article_last_seen_time,
                        "hist_category_last_seen_time": category_last_seen_time,
                    }
                )
                for window in HISTORY_RECENCY_WINDOWS:
                    window_records = article_records[-window:]
                    window_categories = [record["info"]["category"] for record in window_records]
                    window_subcategories = set()
                    window_topics = set()
                    window_entities = set()
                    for record in window_records:
                        window_subcategories |= record["info"]["subcategory_set"]
                        window_topics |= record["info"]["topics_set"]
                        window_entities |= record["info"]["entity_group_set"]
                    row_features[f"hist_last{window}_len"] = len(window_records)
                    row_features[f"hist_last{window}_category_counts"] = dict(Counter(window_categories))
                    row_features[f"hist_last{window}_subcategory_set"] = window_subcategories
                    row_features[f"hist_last{window}_topics_set"] = window_topics
                    row_features[f"hist_last{window}_entity_group_set"] = window_entities
            rows.append(row_features)
    if not rows:
        return pd.DataFrame(columns=["user_id", "hist_recent_articles"])
    return pd.DataFrame(rows)


def add_recent_inview_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (1, 2, 5, 10, 20),
) -> pd.DataFrame:
    impression_articles = (
        df.groupby(["user_id", "impression_id", "impression_time"], sort=False)["article"]
        .agg(list)
        .reset_index()
        .sort_values(["user_id", "impression_time", "impression_id"])
    )

    previous_articles_by_key = {}
    max_window = max(windows)
    for user_id, user_frame in impression_articles.groupby("user_id", sort=False):
        recent_impressions = deque(maxlen=max_window)
        for row in user_frame.itertuples(index=False):
            feature_sets = {}
            for window in windows:
                if len(recent_impressions) <= window:
                    window_lists = list(recent_impressions)
                else:
                    window_lists = list(recent_impressions)[-window:]
                values = set()
                for articles in window_lists:
                    values.update(int(article) for article in articles)
                feature_sets[window] = values
            previous_articles_by_key[(int(user_id), int(row.impression_id))] = feature_sets
            recent_impressions.append([int(article) for article in as_list(row.article)])

    keys = list(zip(df["user_id"].astype(int), df["impression_id"].astype(int)))
    articles = df["article"].astype(int).to_numpy()
    for window in windows:
        df[f"seen_prev_inview_{window}"] = [
            int(article in previous_articles_by_key.get(key, {}).get(window, set()))
            for key, article in zip(keys, articles)
        ]
    return df


def build_transition_lookup(
    history_path: Path,
    user_ids: set[int],
    batch_size: int,
    full_history: bool,
) -> tuple[dict[tuple[int, int], int], dict[int, int], dict[int, int]]:
    pair_counts: Counter[tuple[int, int]] = Counter()
    from_counts: Counter[int] = Counter()
    user_last_article = {}

    if full_history:
        parquet = pq.ParquetFile(history_path)
        columns = ["user_id", "article_id_fixed"]
        frames = (batch.to_pandas() for batch in parquet.iter_batches(batch_size=batch_size, columns=columns))
    else:
        frames = iter_selected_history(history_path, user_ids, batch_size)

    for frame in frames:
        for row in frame.itertuples(index=False):
            article_ids = [int(x) for x in as_list(row.article_id_fixed)]
            if not article_ids:
                continue
            if int(row.user_id) in user_ids:
                user_last_article[int(row.user_id)] = article_ids[-1]
            for from_article, to_article in zip(article_ids[:-1], article_ids[1:]):
                pair_counts[(from_article, to_article)] += 1
                from_counts[from_article] += 1

    return dict(pair_counts), dict(from_counts), user_last_article


def add_transition_features(
    df: pd.DataFrame,
    history_path: Path,
    user_ids: set[int],
    batch_size: int,
    full_history: bool,
) -> pd.DataFrame:
    pair_counts, from_counts, user_last_article = build_transition_lookup(
        history_path=history_path,
        user_ids=user_ids,
        batch_size=batch_size,
        full_history=full_history,
    )

    last_articles = [user_last_article.get(int(user_id), -1) for user_id in df["user_id"]]
    articles = df["article"].astype(int).to_numpy()
    transition_counts = [
        pair_counts.get((int(last_article), int(article)), 0)
        for last_article, article in zip(last_articles, articles)
    ]
    transition_from_counts = [
        from_counts.get(int(last_article), 0)
        for last_article in last_articles
    ]
    df["transition_count_from_last"] = transition_counts
    df["transition_from_count"] = transition_from_counts
    df["transition_prob_from_last"] = np.divide(
        np.asarray(transition_counts, dtype="float64"),
        np.maximum(np.asarray(transition_from_counts, dtype="float64"), 1.0),
    )
    df["transition_has_path_from_last"] = (df["transition_count_from_last"] > 0).astype(int)
    return add_rank_ratio_features(
        df,
        ["transition_prob_from_last", "transition_count_from_last", "transition_from_count"],
    )


def iter_click_prior_history(
    history_path: Path,
    user_ids: set[int],
    batch_size: int,
    full_history: bool,
):
    if full_history:
        parquet = pq.ParquetFile(history_path)
        columns = ["user_id", "article_id_fixed"]
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            yield batch.to_pandas()
    else:
        parquet = pq.ParquetFile(history_path)
        columns = ["user_id", "article_id_fixed"]
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            frame = batch.to_pandas()
            frame = frame[frame["user_id"].isin(user_ids)]
            if not frame.empty:
                yield frame


def valid_tokens(value) -> list:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (set, list, tuple, np.ndarray)):
        return [x for x in value if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return [value]


def update_click_prior_counters(
    article_id: int,
    article_lookup: dict[int, dict],
    article_counter: Counter,
    category_counter: Counter,
    subcategory_counter: Counter,
    topics_counter: Counter,
    entity_counter: Counter,
) -> None:
    article_counter[article_id] += 1
    info = article_lookup.get(article_id)
    if info is None:
        return
    for token in valid_tokens(info.get("category")):
        category_counter[token] += 1
    for token in valid_tokens(info.get("subcategory_set")):
        subcategory_counter[token] += 1
    for token in valid_tokens(info.get("topics_set")):
        topics_counter[token] += 1
    for token in valid_tokens(info.get("entity_group_set")):
        entity_counter[token] += 1


def counter_rank(counter: Counter) -> dict:
    return {
        key: rank
        for rank, (key, _) in enumerate(counter.most_common(), start=1)
    }


def ratio_stats(tokens: list, counter: Counter, denominator: float, prefix: str) -> dict[str, float]:
    if denominator <= 0:
        denominator = 1.0
    ratios = [counter.get(token, 0) / denominator for token in tokens]
    if not ratios:
        ratios = [0.0]
    values = np.asarray(ratios, dtype="float64")
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_max": float(values.max()),
        f"{prefix}_min": float(values.min()),
    }


def build_click_prior_table(
    history_path: Path,
    user_ids: set[int],
    article_lookup: dict[int, dict],
    batch_size: int,
    full_history: bool,
) -> tuple[pd.DataFrame, dict]:
    article_click_count: Counter[int] = Counter()
    article_user_count: Counter[int] = Counter()
    category_click_count = Counter()
    category_user_count = Counter()
    subcategory_click_count = Counter()
    subcategory_user_count = Counter()
    topics_click_count = Counter()
    topics_user_count = Counter()
    entity_click_count = Counter()
    entity_user_count = Counter()

    for frame in iter_click_prior_history(history_path, user_ids, batch_size, full_history):
        for row in frame.itertuples(index=False):
            article_ids = [int(x) for x in as_list(row.article_id_fixed)]
            for article_id in article_ids:
                update_click_prior_counters(
                    article_id,
                    article_lookup,
                    article_click_count,
                    category_click_count,
                    subcategory_click_count,
                    topics_click_count,
                    entity_click_count,
                )
            for article_id in set(article_ids):
                update_click_prior_counters(
                    article_id,
                    article_lookup,
                    article_user_count,
                    category_user_count,
                    subcategory_user_count,
                    topics_user_count,
                    entity_user_count,
                )

    article_rank = counter_rank(article_click_count)
    article_user_rank = counter_rank(article_user_count)
    click_total = float(sum(article_click_count.values()))
    user_total = float(sum(article_user_count.values()))

    rows = []
    for article_id, info in article_lookup.items():
        article_count = article_click_count.get(article_id, 0)
        article_user = article_user_count.get(article_id, 0)
        category_tokens = valid_tokens(info.get("category"))
        subcategory_tokens = valid_tokens(info.get("subcategory_set"))
        topics_tokens = valid_tokens(info.get("topics_set"))
        entity_tokens = valid_tokens(info.get("entity_group_set"))

        row = {
            "article": article_id,
            "click_article_count": article_count,
            "click_article_user_count": article_user,
            "click_article_ratio": article_count / max(click_total, 1.0),
            "click_article_user_ratio": article_user / max(user_total, 1.0),
            "click_article_rank": article_rank.get(article_id, len(article_rank) + 1),
            "click_article_user_rank": article_user_rank.get(article_id, len(article_user_rank) + 1),
            "click_category_ratio": sum(category_click_count.get(token, 0) for token in category_tokens)
            / max(sum(category_click_count.values()), 1.0),
            "click_category_user_ratio": sum(category_user_count.get(token, 0) for token in category_tokens)
            / max(sum(category_user_count.values()), 1.0),
        }
        row.update(
            ratio_stats(
                subcategory_tokens,
                subcategory_click_count,
                float(sum(subcategory_click_count.values())),
                "click_subcategory_ratio",
            )
        )
        row.update(
            ratio_stats(
                subcategory_tokens,
                subcategory_user_count,
                float(sum(subcategory_user_count.values())),
                "click_subcategory_user_ratio",
            )
        )
        row.update(
            ratio_stats(
                topics_tokens,
                topics_click_count,
                float(sum(topics_click_count.values())),
                "click_topics_ratio",
            )
        )
        row.update(
            ratio_stats(
                topics_tokens,
                topics_user_count,
                float(sum(topics_user_count.values())),
                "click_topics_user_ratio",
            )
        )
        row.update(
            ratio_stats(
                entity_tokens,
                entity_click_count,
                float(sum(entity_click_count.values())),
                "click_entity_group_ratio",
            )
        )
        row.update(
            ratio_stats(
                entity_tokens,
                entity_user_count,
                float(sum(entity_user_count.values())),
                "click_entity_group_user_ratio",
            )
        )
        rows.append(row)

    diagnostics = {
        "click_prior_articles": len(article_click_count),
        "click_prior_total_events": int(click_total),
        "click_prior_unique_user_article_events": int(user_total),
    }
    return pd.DataFrame(rows), diagnostics


def add_click_prior_features(
    df: pd.DataFrame,
    history_path: Path,
    user_ids: set[int],
    article_lookup: dict[int, dict],
    batch_size: int,
    full_history: bool,
) -> pd.DataFrame:
    prior_df, diagnostics = build_click_prior_table(
        history_path=history_path,
        user_ids=user_ids,
        article_lookup=article_lookup,
        batch_size=batch_size,
        full_history=full_history,
    )
    print(f"Click prior diagnostics: {diagnostics}")
    df = df.merge(prior_df, on="article", how="left")
    rank_columns = [col for col in prior_df.columns if col != "article"]
    return add_rank_ratio_features(df, rank_columns)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["impression_hour"] = df["impression_time"].dt.hour
    df["impression_weekday"] = df["impression_time"].dt.weekday
    delay = df["impression_time"] - df["published_time"]
    df["article_age_hours"] = delay.dt.total_seconds() / 3600.0
    df["article_age_days"] = df["article_age_hours"] / 24.0
    df["is_fresh_3h"] = (df["article_age_hours"] <= 3).astype(int)
    df["is_fresh_24h"] = (df["article_age_hours"] <= 24).astype(int)
    df["is_fresh_7d"] = (df["article_age_days"] <= 7).astype(int)
    return df


def add_history_match_features(df: pd.DataFrame, with_history_interest: bool) -> pd.DataFrame:
    if "hist_recent_articles" not in df.columns:
        df["hist_recent_articles"] = [set() for _ in range(len(df))]
    df["hist_has_seen_article"] = [
        int(article in recent) if isinstance(recent, set) else 0
        for article, recent in zip(df["article"], df["hist_recent_articles"])
    ]
    if with_history_interest:
        if "hist_article_last_seen_time" not in df.columns:
            df["hist_article_last_seen_time"] = [{} for _ in range(len(df))]
        if "hist_category_last_seen_time" not in df.columns:
            df["hist_category_last_seen_time"] = [{} for _ in range(len(df))]
        df["hist_hours_since_article_seen"] = [
            hours_since_lookup(seen_times, article, current_time)
            for seen_times, article, current_time in zip(
                df["hist_article_last_seen_time"],
                df["article"],
                df["impression_time"],
            )
        ]
        df["hist_hours_since_same_category"] = [
            hours_since_lookup(seen_times, category, current_time)
            for seen_times, category, current_time in zip(
                df["hist_category_last_seen_time"],
                df["category"],
                df["impression_time"],
            )
        ]
        df["hist_log_hours_since_article_seen"] = np.log1p(
            np.maximum(df["hist_hours_since_article_seen"], 0)
        )
        df["hist_log_hours_since_same_category"] = np.log1p(
            np.maximum(df["hist_hours_since_same_category"], 0)
        )
        df["hist_same_category_seen_24h"] = (
            (df["hist_hours_since_same_category"] >= 0)
            & (df["hist_hours_since_same_category"] <= 24)
        ).astype(int)
        df["hist_same_category_seen_7d"] = (
            (df["hist_hours_since_same_category"] >= 0)
            & (df["hist_hours_since_same_category"] <= 24 * 7)
        ).astype(int)
    df["hist_top_category_match"] = (df["category"] == df["hist_top_category"]).astype(int)
    df["hist_last_category_match"] = (df["category"] == df["hist_last_category"]).astype(int)
    drop_columns = ["hist_recent_articles"]
    if with_history_interest:
        drop_columns += ["hist_article_last_seen_time", "hist_category_last_seen_time"]
    return df.drop(columns=[col for col in drop_columns if col in df.columns])


def add_content_overlap_features(df: pd.DataFrame, with_history_interest: bool) -> pd.DataFrame:
    empty_counts = {}
    if "hist_len" not in df.columns:
        df["hist_len"] = 0
    if "hist_category_counts" not in df.columns:
        df["hist_category_counts"] = [empty_counts for _ in range(len(df))]

    category_match_counts = []
    for category, counts in zip(df["category"], df["hist_category_counts"]):
        if not isinstance(counts, dict):
            category_match_counts.append(0)
        else:
            category_match_counts.append(counts.get(category, 0))
    df["hist_same_category_count"] = category_match_counts
    df["hist_same_category_ratio"] = df["hist_same_category_count"] / df["hist_len"].replace(0, np.nan)
    if with_history_interest:
        for numeric_col in ["hist_valid_article_len", "hist_read_time_sum", "hist_scroll_sum", "hist_decay_total"]:
            if numeric_col not in df.columns:
                df[numeric_col] = 0
        for dict_col in [
            "hist_category_read_time_sums",
            "hist_category_scroll_sums",
            "hist_category_decay_scores",
        ]:
            if dict_col not in df.columns:
                df[dict_col] = [{} for _ in range(len(df))]
        df["hist_same_category_read_time_sum"] = [
            dict_numeric_lookup(values, category)
            for values, category in zip(df["hist_category_read_time_sums"], df["category"])
        ]
        df["hist_same_category_read_time_ratio"] = (
            df["hist_same_category_read_time_sum"] / df["hist_read_time_sum"].replace(0, np.nan)
        )
        df["hist_same_category_scroll_sum"] = [
            dict_numeric_lookup(values, category)
            for values, category in zip(df["hist_category_scroll_sums"], df["category"])
        ]
        df["hist_same_category_scroll_ratio"] = (
            df["hist_same_category_scroll_sum"] / df["hist_scroll_sum"].replace(0, np.nan)
        )
        df["hist_same_category_decay_score"] = [
            dict_numeric_lookup(values, category)
            for values, category in zip(df["hist_category_decay_scores"], df["category"])
        ]
        df["hist_same_category_decay_ratio"] = (
            df["hist_same_category_decay_score"] / df["hist_decay_total"].replace(0, np.nan)
        )

        for window in HISTORY_RECENCY_WINDOWS:
            len_col = f"hist_last{window}_len"
            count_col = f"hist_last{window}_category_counts"
            if len_col not in df.columns:
                df[len_col] = 0
            if count_col not in df.columns:
                df[count_col] = [{} for _ in range(len(df))]
            df[f"hist_last{window}_same_category_count"] = [
                dict_numeric_lookup(values, category)
                for values, category in zip(df[count_col], df["category"])
            ]
            df[f"hist_last{window}_same_category_ratio"] = (
                df[f"hist_last{window}_same_category_count"] / df[len_col].replace(0, np.nan)
            )

    for prefix, article_col, history_col in [
        ("subcategory", "subcategory_set", "hist_subcategory_set"),
        ("topics", "topics_set", "hist_topics_set"),
        ("entity_group", "entity_group_set", "hist_entity_group_set"),
    ]:
        if history_col not in df.columns:
            df[history_col] = [set() for _ in range(len(df))]
        df[f"{prefix}_history_overlap"] = [
            overlap_count(article_values, history_values)
            for article_values, history_values in zip(df[article_col], df[history_col])
        ]
        df[f"{prefix}_history_jaccard"] = [
            jaccard(article_values, history_values)
            for article_values, history_values in zip(df[article_col], df[history_col])
        ]

    if with_history_interest:
        for window in HISTORY_RECENCY_WINDOWS:
            for prefix, article_col, history_col in [
                ("subcategory", "subcategory_set", f"hist_last{window}_subcategory_set"),
                ("topics", "topics_set", f"hist_last{window}_topics_set"),
                ("entity_group", "entity_group_set", f"hist_last{window}_entity_group_set"),
            ]:
                if history_col not in df.columns:
                    df[history_col] = [set() for _ in range(len(df))]
                df[f"{prefix}_last{window}_history_overlap"] = [
                    overlap_count(article_values, history_values)
                    for article_values, history_values in zip(df[article_col], df[history_col])
                ]
                df[f"{prefix}_last{window}_history_jaccard"] = [
                    jaccard(article_values, history_values)
                    for article_values, history_values in zip(df[article_col], df[history_col])
                ]

    return df


def rowwise_sparse_dot(left_matrix, right_matrix, chunk_size: int = 200_000) -> np.ndarray:
    values = np.zeros(left_matrix.shape[0], dtype=np.float32)
    for start in range(0, left_matrix.shape[0], chunk_size):
        end = min(start + chunk_size, left_matrix.shape[0])
        values[start:end] = np.asarray(
            left_matrix[start:end].multiply(right_matrix[start:end]).sum(axis=1)
        ).ravel()
    return values


def add_tfidf_similarity_features(df: pd.DataFrame) -> pd.DataFrame:
    text_pairs = [
        ("category", "category_text", "hist_category_text"),
        ("subcategory", "subcategory_text", "hist_subcategory_text"),
        ("topics", "topics_text", "hist_topics_text"),
        ("entity_group", "entity_group_text", "hist_entity_group_text"),
    ]
    for prefix, article_text_col, history_text_col in text_pairs:
        article_text = df[article_text_col].fillna("").astype(str)
        history_text = df[history_text_col].fillna("").astype(str)
        corpus = pd.concat([article_text.drop_duplicates(), history_text.drop_duplicates()], ignore_index=True)
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1)
        vectorizer.fit(corpus)
        article_matrix = vectorizer.transform(article_text)
        history_matrix = vectorizer.transform(history_text)
        sim_col = f"{prefix}_tfidf_sim"
        rank_col = f"{prefix}_tfidf_rank_in_impression"
        df[sim_col] = rowwise_sparse_dot(article_matrix, history_matrix)
        df[rank_col] = (
            df.groupby("impression_id", sort=False)[sim_col]
            .rank(ascending=False, method="average")
            .div(df["n_candidates"])
        )
    return df


def safe_normalize(values: np.ndarray) -> np.ndarray:
    return normalize(values, norm="l2").astype(np.float32)


def normalize_embedding_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def load_embedding_matrix(path: Path, vector_column: str) -> tuple[dict[int, int], np.ndarray]:
    print(f"Loading embeddings from {path}")
    frame = pd.read_parquet(path, columns=["article_id", vector_column])
    article_ids = frame["article_id"].astype(int).to_numpy()
    matrix = np.stack(frame[vector_column].map(np.asarray).to_numpy()).astype(np.float32)
    matrix = normalize_embedding_matrix(matrix)
    article_to_idx = {int(article_id): idx for idx, article_id in enumerate(article_ids)}
    del frame
    gc.collect()
    print(f"Loaded {len(article_to_idx):,} article embeddings with dim={matrix.shape[1]}")
    return article_to_idx, matrix


def build_user_embedding_matrices(
    history_path: Path,
    user_ids: set[int],
    article_to_idx: dict[int, int],
    article_matrix: np.ndarray,
    max_history_len: int,
    batch_size: int,
) -> dict[str, tuple[dict[int, int], np.ndarray]]:
    user_list = []
    mean_vectors = []
    recent_vectors = []
    readtime_vectors = []

    for frame in iter_selected_history(history_path, user_ids, batch_size):
        for row in frame.itertuples(index=False):
            article_ids = [int(x) for x in as_list(row.article_id_fixed)][-max_history_len:]
            indices = [article_to_idx[article_id] for article_id in article_ids if article_id in article_to_idx]
            if not indices:
                continue

            history_matrix = article_matrix[indices]
            mean_vec = history_matrix.mean(axis=0)

            recent_indices = indices[-5:]
            recent_vec = article_matrix[recent_indices].mean(axis=0)

            raw_read_times = as_list(row.read_time_fixed)[-max_history_len:]
            weighted_pairs = []
            for article_id, read_time in zip(article_ids, raw_read_times):
                idx = article_to_idx.get(article_id)
                if idx is None:
                    continue
                try:
                    weight = math.log1p(float(read_time)) if read_time is not None else 0.0
                except (TypeError, ValueError):
                    weight = 0.0
                if not math.isfinite(weight) or weight < 0:
                    weight = 0.0
                weighted_pairs.append((idx, weight))
            weights = np.asarray([weight for _, weight in weighted_pairs], dtype=np.float32)
            if len(weighted_pairs) and float(weights.sum()) > 0:
                weighted_indices = [idx for idx, _ in weighted_pairs]
                readtime_vec = np.average(article_matrix[weighted_indices], axis=0, weights=weights)
            else:
                readtime_vec = mean_vec

            user_list.append(int(row.user_id))
            mean_vectors.append(mean_vec)
            recent_vectors.append(recent_vec)
            readtime_vectors.append(readtime_vec)

    if not user_list:
        empty = np.zeros((0, article_matrix.shape[1]), dtype=np.float32)
        return {
            "mean": ({}, empty),
            "recent": ({}, empty),
            "readtime": ({}, empty),
        }

    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_list)}
    return {
        "mean": (user_to_idx, normalize_embedding_matrix(np.vstack(mean_vectors))),
        "recent": (user_to_idx, normalize_embedding_matrix(np.vstack(recent_vectors))),
        "readtime": (user_to_idx, normalize_embedding_matrix(np.vstack(readtime_vectors))),
    }


def add_embedding_similarity_features(
    df: pd.DataFrame,
    article_to_idx: dict[int, int],
    article_matrix: np.ndarray,
    user_embedding_bundle: dict[str, tuple[dict[int, int], np.ndarray]],
    prefix: str,
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    article_indices = df["article"].map(article_to_idx).fillna(-1).astype(np.int32).to_numpy()
    for user_prefix, (user_to_idx, user_matrix) in user_embedding_bundle.items():
        sim_col = f"{prefix}_{user_prefix}_embedding_cosine"
        if user_matrix.shape[0] == 0:
            df[sim_col] = 0.0
        else:
            user_indices = df["user_id"].map(user_to_idx).fillna(-1).astype(np.int32).to_numpy()
            sims = np.zeros(len(df), dtype=np.float32)
            for start in range(0, len(df), chunk_size):
                end = min(start + chunk_size, len(df))
                article_chunk = article_indices[start:end]
                user_chunk = user_indices[start:end]
                valid = (article_chunk >= 0) & (user_chunk >= 0)
                if valid.any():
                    chunk_sims = sims[start:end]
                    chunk_sims[valid] = np.einsum(
                        "ij,ij->i",
                        article_matrix[article_chunk[valid]],
                        user_matrix[user_chunk[valid]],
                    )
                    sims[start:end] = chunk_sims
            df[sim_col] = sims

        group = df.groupby("impression_id", sort=False)[sim_col]
        df[f"{sim_col}_rank_desc_in_impression"] = (
            group.rank(ascending=False, method="average").div(df["n_candidates"])
        )
        df[f"{sim_col}_minus_mean_in_impression"] = df[sim_col] - group.transform("mean")
    return df


def add_svd_similarity_features(df: pd.DataFrame, n_components: int) -> pd.DataFrame:
    text_pairs = [
        ("topics", df["topics_text"].fillna("").astype(str), df["hist_topics_text"].fillna("").astype(str)),
        (
            "multi",
            (
                df["category_text"].fillna("").astype(str)
                + " "
                + df["subcategory_text"].fillna("").astype(str)
                + " "
                + df["topics_text"].fillna("").astype(str)
            ),
            (
                df["hist_category_text"].fillna("").astype(str)
                + " "
                + df["hist_subcategory_text"].fillna("").astype(str)
                + " "
                + df["hist_topics_text"].fillna("").astype(str)
            ),
        ),
    ]

    for prefix, article_text, history_text in text_pairs:
        corpus = pd.concat([article_text.drop_duplicates(), history_text.drop_duplicates()], ignore_index=True)
        vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1)
        corpus_matrix = vectorizer.fit_transform(corpus)
        max_components = min(corpus_matrix.shape[0] - 1, corpus_matrix.shape[1] - 1, n_components)
        sim_col = f"{prefix}_count_svd_sim"
        rank_col = f"{prefix}_count_svd_rank_in_impression"
        if max_components < 2:
            df[sim_col] = 0.0
            df[rank_col] = 1.0
            continue
        svd = TruncatedSVD(n_components=max_components, random_state=2024)
        svd.fit(corpus_matrix)
        article_embeddings = safe_normalize(svd.transform(vectorizer.transform(article_text)))
        history_embeddings = safe_normalize(svd.transform(vectorizer.transform(history_text)))
        df[sim_col] = np.sum(article_embeddings * history_embeddings, axis=1).astype(np.float32)
        df[rank_col] = (
            df.groupby("impression_id", sort=False)[sim_col]
            .rank(ascending=False, method="average")
            .div(df["n_candidates"])
        )

    return df


def add_rank_ratio_features(df: pd.DataFrame, columns: list[str], suffix: str = "in_impression") -> pd.DataFrame:
    new_columns = {}
    for col in columns:
        if col not in df.columns:
            continue
        safe_col = df[col].fillna(0)
        group = df.groupby("impression_id", sort=False)[col]
        new_columns[f"{col}_rank_desc_{suffix}"] = group.rank(
            ascending=False,
            method="average",
        ).div(df["n_candidates"])
        new_columns[f"{col}_rank_asc_{suffix}"] = group.rank(
            ascending=True,
            method="average",
        ).div(df["n_candidates"])
        denom = group.transform("sum").replace(0, np.nan)
        new_columns[f"{col}_ratio_{suffix}"] = safe_col / denom
    if new_columns:
        df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)
    return df


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    new_columns = {}
    for col in LOG_FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
        new_columns[f"log1p_{col}"] = np.log1p(np.maximum(values, 0))
    if new_columns:
        df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)
    if "article_age_hours" in df.columns and "candidate_position" in df.columns:
        df["log_age_x_position"] = df["log1p_article_age_hours"] * np.log1p(df["candidate_position"] + 1)
    if "pageview_inview_ratio" in df.columns and "hist_same_category_ratio" in df.columns:
        df["popularity_x_hist_category_ratio"] = df["pageview_inview_ratio"] * df["hist_same_category_ratio"]
    if "article_hour_inview_count" in df.columns and "hist_same_category_ratio" in df.columns:
        df["hour_trend_x_hist_category_ratio"] = df["article_hour_inview_count"] * df["hist_same_category_ratio"]
    return df


def add_impression_context_features(df: pd.DataFrame) -> pd.DataFrame:
    rank_columns = [col for col in IMPRESSION_CONTEXT_COLUMNS if col in df.columns]
    return add_rank_ratio_features(df, rank_columns, suffix="context")


def ensure_trend_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["_read_time_for_trend"] = np.where(
        df["scroll_percentage"].notna(),
        pd.to_numeric(df["read_time"], errors="coerce").fillna(0),
        0,
    )
    df["_read_time_per_inview"] = df["_read_time_for_trend"] / df["n_candidates"].replace(0, np.nan)
    df["_event_count"] = 1.0
    return df


def add_inview_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_trend_base_columns(df)
    df["_impression_hour_bucket"] = df["impression_time"].dt.floor("h")
    df["_impression_5min_bucket"] = df["impression_time"].dt.floor("5min")

    article_agg = (
        df.groupby("article", sort=False)
        .agg(
            article_inview_count=("impression_id", "size"),
            article_inview_user_count=("user_id", "nunique"),
            article_inview_session_count=("session_id", "nunique"),
            article_inview_read_time_sum=("_read_time_per_inview", "sum"),
            article_inview_read_time_mean=("_read_time_per_inview", "mean"),
            article_inview_scroll_mean=("scroll_percentage", "mean"),
            article_candidate_position_mean=("candidate_position", "mean"),
            article_candidate_position_min=("candidate_position", "min"),
        )
        .reset_index()
    )
    df = df.merge(article_agg, on="article", how="left")

    hour_agg = (
        df.groupby(["article", "_impression_hour_bucket"], sort=False)
        .agg(
            article_hour_inview_count=("impression_id", "size"),
            article_hour_inview_user_count=("user_id", "nunique"),
            article_hour_read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
    )
    df = df.merge(hour_agg, on=["article", "_impression_hour_bucket"], how="left")

    five_min_agg = (
        df.groupby(["article", "_impression_5min_bucket"], sort=False)
        .agg(
            article_5min_inview_count=("impression_id", "size"),
            article_5min_inview_user_count=("user_id", "nunique"),
            article_5min_read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
    )
    df = df.merge(five_min_agg, on=["article", "_impression_5min_bucket"], how="left")

    user_article_agg = (
        df.groupby(["user_id", "article"], sort=False)
        .agg(
            user_article_inview_count=("impression_id", "size"),
            user_article_read_time_sum=("_read_time_per_inview", "sum"),
            user_article_scroll_mean=("scroll_percentage", "mean"),
            user_article_position_mean=("candidate_position", "mean"),
        )
        .reset_index()
    )
    df = df.merge(user_article_agg, on=["user_id", "article"], how="left")

    rank_columns = [
        "article_inview_count",
        "article_inview_user_count",
        "article_inview_read_time_sum",
        "article_candidate_position_mean",
        "article_hour_inview_count",
        "article_hour_read_time_sum",
        "article_5min_inview_count",
        "article_5min_read_time_sum",
        "user_article_inview_count",
        "user_article_read_time_sum",
    ]
    return add_rank_ratio_features(df, rank_columns)


def add_category_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_trend_base_columns(df)
    df["_impression_hour_bucket"] = df["impression_time"].dt.floor("h")
    df["_impression_5min_bucket"] = df["impression_time"].dt.floor("5min")

    rank_columns = []
    for source_col, prefix in [
        ("category", "category"),
        ("subcategory_first", "subcat_first"),
    ]:
        overall_agg = (
            df.groupby(source_col, sort=False)
            .agg(
                **{
                    f"{prefix}_inview_count": ("impression_id", "size"),
                    f"{prefix}_inview_user_count": ("user_id", "nunique"),
                    f"{prefix}_read_time_sum": ("_read_time_per_inview", "sum"),
                    f"{prefix}_read_time_mean": ("_read_time_per_inview", "mean"),
                }
            )
            .reset_index()
        )
        df = df.merge(overall_agg, on=source_col, how="left")

        hour_agg = (
            df.groupby([source_col, "_impression_hour_bucket"], sort=False)
            .agg(
                **{
                    f"{prefix}_hour_inview_count": ("impression_id", "size"),
                    f"{prefix}_hour_inview_user_count": ("user_id", "nunique"),
                    f"{prefix}_hour_read_time_sum": ("_read_time_per_inview", "sum"),
                }
            )
            .reset_index()
        )
        df = df.merge(hour_agg, on=[source_col, "_impression_hour_bucket"], how="left")

        five_min_agg = (
            df.groupby([source_col, "_impression_5min_bucket"], sort=False)
            .agg(
                **{
                    f"{prefix}_5min_inview_count": ("impression_id", "size"),
                    f"{prefix}_5min_inview_user_count": ("user_id", "nunique"),
                    f"{prefix}_5min_read_time_sum": ("_read_time_per_inview", "sum"),
                }
            )
            .reset_index()
        )
        df = df.merge(five_min_agg, on=[source_col, "_impression_5min_bucket"], how="left")

        rank_columns.extend(
            [
                f"{prefix}_inview_count",
                f"{prefix}_inview_user_count",
                f"{prefix}_read_time_sum",
                f"{prefix}_hour_inview_count",
                f"{prefix}_hour_inview_user_count",
                f"{prefix}_hour_read_time_sum",
                f"{prefix}_5min_inview_count",
                f"{prefix}_5min_inview_user_count",
                f"{prefix}_5min_read_time_sum",
            ]
        )
    return add_rank_ratio_features(df, rank_columns)


def add_article_rolling_trend_features(df: pd.DataFrame, with_extended_rolling: bool = False) -> pd.DataFrame:
    df = ensure_trend_base_columns(df)
    stats = (
        df[["article", "impression_time", "_event_count", "_read_time_per_inview"]]
        .groupby(["article", "impression_time"], sort=False)
        .agg(
            event_count=("_event_count", "sum"),
            read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
        .sort_values(["article", "impression_time"])
        .reset_index(drop=True)
    )

    feature_frame = stats[["article", "impression_time"]].copy()
    grouped = stats.groupby("article", sort=False)
    feature_frame["article_roll_count_past_all"] = grouped["event_count"].cumsum() - stats["event_count"]
    feature_frame["article_roll_read_time_past_all"] = (
        grouped["read_time_sum"].cumsum() - stats["read_time_sum"]
    )

    reverse_stats = stats.sort_values(["article", "impression_time"], ascending=[True, False])
    reverse_grouped = reverse_stats.groupby("article", sort=False)
    feature_frame.loc[reverse_stats.index, "article_roll_count_future_all"] = (
        reverse_grouped["event_count"].cumsum() - reverse_stats["event_count"]
    ).to_numpy()
    feature_frame.loc[reverse_stats.index, "article_roll_read_time_future_all"] = (
        reverse_grouped["read_time_sum"].cumsum() - reverse_stats["read_time_sum"]
    ).to_numpy()

    min_time = stats["impression_time"].min()
    max_time = stats["impression_time"].max()
    windows = BASE_ROLLING_WINDOWS + (EXTENDED_ROLLING_WINDOWS if with_extended_rolling else [])
    for window, suffix in windows:
        for metric_col, metric_name in [("event_count", "count"), ("read_time_sum", "read_time")]:
            past_values = pd.Series(0.0, index=stats.index, dtype="float64")
            future_values = pd.Series(0.0, index=stats.index, dtype="float64")

            for _, group in stats.groupby("article", sort=False):
                ordered = group.sort_values("impression_time")
                past = (
                    ordered.set_index("impression_time")[metric_col]
                    .rolling(window, closed="left")
                    .sum()
                    .fillna(0)
                )
                past_values.loc[ordered.index] = past.to_numpy()

                reversed_group = ordered.sort_values("impression_time", ascending=False).copy()
                reversed_group["_reverse_time"] = max_time - (reversed_group["impression_time"] - min_time)
                future = (
                    reversed_group.set_index("_reverse_time")[metric_col]
                    .rolling(window, closed="left")
                    .sum()
                    .fillna(0)
                )
                future_values.loc[reversed_group.index] = future.to_numpy()

            past_col = f"article_roll_{metric_name}_past_{suffix}"
            future_col = f"article_roll_{metric_name}_future_{suffix}"
            both_col = f"article_roll_{metric_name}_past_future_{suffix}"
            feature_frame[past_col] = past_values.to_numpy()
            feature_frame[future_col] = future_values.to_numpy()
            feature_frame[both_col] = feature_frame[past_col] + feature_frame[future_col]

    feature_frame["article_roll_count_past_future_all"] = (
        feature_frame["article_roll_count_past_all"] + feature_frame["article_roll_count_future_all"]
    )
    feature_frame["article_roll_read_time_past_future_all"] = (
        feature_frame["article_roll_read_time_past_all"] + feature_frame["article_roll_read_time_future_all"]
    )

    df = df.merge(feature_frame, on=["article", "impression_time"], how="left")
    rank_columns = [
        col
        for col in feature_frame.columns
        if col not in ["article", "impression_time"]
        and (
            col.endswith("_all")
            or any(col.endswith(f"_{suffix}") for _, suffix in windows)
        )
    ]
    return add_rank_ratio_features(df, rank_columns)


def add_user_article_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_trend_base_columns(df)
    df["_impression_hour_bucket"] = df["impression_time"].dt.floor("h")
    df["_impression_5min_bucket"] = df["impression_time"].dt.floor("5min")

    hour_agg = (
        df.groupby(["user_id", "article", "_impression_hour_bucket"], sort=False)
        .agg(
            user_article_hour_inview_count=("impression_id", "size"),
            user_article_hour_read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
    )
    df = df.merge(hour_agg, on=["user_id", "article", "_impression_hour_bucket"], how="left")

    five_min_agg = (
        df.groupby(["user_id", "article", "_impression_5min_bucket"], sort=False)
        .agg(
            user_article_5min_inview_count=("impression_id", "size"),
            user_article_5min_read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
    )
    df = df.merge(five_min_agg, on=["user_id", "article", "_impression_5min_bucket"], how="left")

    stats = (
        df[["user_id", "article", "impression_time", "_event_count", "_read_time_per_inview"]]
        .groupby(["user_id", "article", "impression_time"], sort=False)
        .agg(
            event_count=("_event_count", "sum"),
            read_time_sum=("_read_time_per_inview", "sum"),
        )
        .reset_index()
        .sort_values(["user_id", "article", "impression_time"])
        .reset_index(drop=True)
    )
    feature_frame = stats[["user_id", "article", "impression_time"]].copy()
    grouped = stats.groupby(["user_id", "article"], sort=False)
    feature_frame["user_article_roll_count_past_all"] = grouped["event_count"].cumsum() - stats["event_count"]
    feature_frame["user_article_roll_read_time_past_all"] = (
        grouped["read_time_sum"].cumsum() - stats["read_time_sum"]
    )

    reverse_stats = stats.sort_values(["user_id", "article", "impression_time"], ascending=[True, True, False])
    reverse_grouped = reverse_stats.groupby(["user_id", "article"], sort=False)
    feature_frame.loc[reverse_stats.index, "user_article_roll_count_future_all"] = (
        reverse_grouped["event_count"].cumsum() - reverse_stats["event_count"]
    ).to_numpy()
    feature_frame.loc[reverse_stats.index, "user_article_roll_read_time_future_all"] = (
        reverse_grouped["read_time_sum"].cumsum() - reverse_stats["read_time_sum"]
    ).to_numpy()
    feature_frame["user_article_roll_count_past_future_all"] = (
        feature_frame["user_article_roll_count_past_all"]
        + feature_frame["user_article_roll_count_future_all"]
    )
    feature_frame["user_article_roll_read_time_past_future_all"] = (
        feature_frame["user_article_roll_read_time_past_all"]
        + feature_frame["user_article_roll_read_time_future_all"]
    )
    df = df.merge(feature_frame, on=["user_id", "article", "impression_time"], how="left")

    rank_columns = [
        "user_article_hour_inview_count",
        "user_article_hour_read_time_sum",
        "user_article_5min_inview_count",
        "user_article_5min_read_time_sum",
        "user_article_roll_count_past_all",
        "user_article_roll_read_time_past_all",
        "user_article_roll_count_future_all",
        "user_article_roll_read_time_future_all",
        "user_article_roll_count_past_future_all",
        "user_article_roll_read_time_past_future_all",
    ]
    return add_rank_ratio_features(df, rank_columns)


def clean_frame(df: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype("object").where(df[col].notna(), "missing").astype(str)
    numeric_columns = [col for col in df.columns if col not in categorical_columns + META_COLUMNS]
    for col in numeric_columns:
        if col != "target":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def build_split(
    split: str,
    data_dir: Path,
    articles: pd.DataFrame,
    max_impressions: int,
    history_max_len: int,
    batch_size: int,
    with_content_sim: bool,
    with_svd_sim: bool,
    svd_components: int,
    with_inview_trend: bool,
    with_rolling_trend: bool,
    with_user_trend: bool,
    with_category_trend: bool,
    with_history_interest: bool,
    with_extended_rolling: bool,
    with_impression_context: bool,
    with_log_features: bool,
    with_recent_inview: bool,
    with_transition_features: bool,
    transition_full_history: bool,
    with_click_priors: bool,
    click_priors_full_history: bool,
    embedding_sources: dict[str, tuple[dict[int, int], np.ndarray]],
) -> pd.DataFrame:
    split_dir = data_dir / split
    print(f"Reading {split} behaviors: first {max_impressions:,} impressions")
    behaviors = read_parquet_head(
        split_dir / "behaviors.parquet",
        BEHAVIOR_COLUMNS,
        max_rows=max_impressions,
        batch_size=batch_size,
    )
    print(f"Exploding {len(behaviors):,} impressions into candidate rows")
    df = explode_behaviors(behaviors)
    df = df.merge(articles, on="article", how="left")
    df = add_time_features(df)

    user_ids = set(df["user_id"].dropna().astype(int).unique().tolist())
    print(f"Building history features for {len(user_ids):,} users from {split}/history.parquet")
    history = build_history_features(
        split_dir / "history.parquet",
        user_ids=user_ids,
        article_lookup=build_article_lookup(articles),
        max_history_len=history_max_len,
        batch_size=batch_size,
        with_history_interest=with_history_interest,
    )
    df = df.merge(history, on="user_id", how="left")
    df = add_history_match_features(df, with_history_interest=with_history_interest)
    df = add_content_overlap_features(df, with_history_interest=with_history_interest)
    article_lookup = build_article_lookup(articles)
    if with_click_priors:
        print("Adding historical click prior features")
        df = add_click_prior_features(
            df,
            history_path=split_dir / "history.parquet",
            user_ids=user_ids,
            article_lookup=article_lookup,
            batch_size=batch_size,
            full_history=click_priors_full_history,
        )
    if with_recent_inview:
        print("Adding recent user in-view repetition features")
        df = add_recent_inview_features(df)
    if with_transition_features:
        print("Adding history transition probability features")
        df = add_transition_features(
            df,
            history_path=split_dir / "history.parquet",
            user_ids=user_ids,
            batch_size=batch_size,
            full_history=transition_full_history,
        )
    for embedding_name, (article_to_idx, article_matrix) in embedding_sources.items():
        print(f"Adding {embedding_name} embedding similarity features")
        user_embedding_bundle = build_user_embedding_matrices(
            split_dir / "history.parquet",
            user_ids=user_ids,
            article_to_idx=article_to_idx,
            article_matrix=article_matrix,
            max_history_len=history_max_len,
            batch_size=batch_size,
        )
        df = add_embedding_similarity_features(
            df,
            article_to_idx=article_to_idx,
            article_matrix=article_matrix,
            user_embedding_bundle=user_embedding_bundle,
            prefix=embedding_name,
        )
        del user_embedding_bundle
        gc.collect()
    if with_inview_trend:
        print("Adding in-view trend/exposure features")
        df = add_inview_trend_features(df)
    if with_rolling_trend:
        print("Adding rolling article trend features")
        df = add_article_rolling_trend_features(df, with_extended_rolling=with_extended_rolling)
    if with_user_trend:
        print("Adding user-article repeat trend features")
        df = add_user_article_trend_features(df)
    if with_category_trend:
        print("Adding category/subcategory trend features")
        df = add_category_trend_features(df)
    if with_impression_context:
        print("Adding impression-level rank/ratio context features")
        df = add_impression_context_features(df)
    if with_log_features:
        print("Adding log and interaction features")
        df = add_log_features(df)
    if with_content_sim:
        print("Adding TF-IDF content similarity features")
        df = add_tfidf_similarity_features(df)
    if with_svd_sim:
        print("Adding SVD content similarity features")
        df = add_svd_similarity_features(df, n_components=svd_components)
    drop_columns = [col for col in CONTENT_TEMP_COLUMNS + TREND_TEMP_COLUMNS if col in df.columns]
    df = df.drop(columns=drop_columns)
    df = clean_frame(df, CATEGORICAL_COLUMNS)
    df = df.sort_values(["impression_id", "candidate_position"]).reset_index(drop=True)
    print(f"{split} dataset: {len(df):,} rows, {df['impression_id'].nunique():,} impressions")
    return df


def main():
    parser = argparse.ArgumentParser(description="Build a lightweight CatBoost ranking dataset for EB-NeRD.")
    parser.add_argument("--data-dir", default="data/Ebnerd")
    parser.add_argument("--output-dir", default="data/catboost_local")
    parser.add_argument("--train-impressions", type=int, default=30_000)
    parser.add_argument("--valid-impressions", type=int, default=10_000)
    parser.add_argument("--history-max-len", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--drop-future-info", action="store_true")
    parser.add_argument("--with-content-sim", action="store_true")
    parser.add_argument("--with-svd-sim", action="store_true")
    parser.add_argument("--svd-components", type=int, default=50)
    parser.add_argument("--with-inview-trend", action="store_true")
    parser.add_argument("--with-rolling-trend", action="store_true")
    parser.add_argument("--with-user-trend", action="store_true")
    parser.add_argument("--with-category-trend", action="store_true")
    parser.add_argument("--with-history-interest", action="store_true")
    parser.add_argument("--with-extended-rolling", action="store_true")
    parser.add_argument("--with-impression-context", action="store_true")
    parser.add_argument("--with-log-features", action="store_true")
    parser.add_argument("--with-recent-inview", action="store_true")
    parser.add_argument("--with-transition-features", action="store_true")
    parser.add_argument("--transition-full-history", action="store_true")
    parser.add_argument("--with-click-priors", action="store_true")
    parser.add_argument("--click-priors-full-history", action="store_true")
    parser.add_argument("--with-contrastive-sim", action="store_true")
    parser.add_argument("--with-image-sim", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading article features")
    articles = load_articles(data_dir / "articles.parquet", drop_future_info=args.drop_future_info)
    embedding_sources = {}
    if args.with_contrastive_sim:
        embedding_sources["contrastive"] = load_embedding_matrix(
            data_dir / "contrastive_vector.parquet",
            "contrastive_vector",
        )
    if args.with_image_sim:
        embedding_sources["image"] = load_embedding_matrix(
            data_dir / "image_embeddings.parquet",
            "image_embedding",
        )
    train_df = build_split(
        "train",
        data_dir,
        articles,
        max_impressions=args.train_impressions,
        history_max_len=args.history_max_len,
        batch_size=args.batch_size,
        with_content_sim=args.with_content_sim,
        with_svd_sim=args.with_svd_sim,
        svd_components=args.svd_components,
        with_inview_trend=args.with_inview_trend,
        with_rolling_trend=args.with_rolling_trend,
        with_user_trend=args.with_user_trend,
        with_category_trend=args.with_category_trend,
        with_history_interest=args.with_history_interest,
        with_extended_rolling=args.with_extended_rolling,
        with_impression_context=args.with_impression_context,
        with_log_features=args.with_log_features,
        with_recent_inview=args.with_recent_inview,
        with_transition_features=args.with_transition_features,
        transition_full_history=args.transition_full_history,
        with_click_priors=args.with_click_priors,
        click_priors_full_history=args.click_priors_full_history,
        embedding_sources=embedding_sources,
    )
    valid_df = build_split(
        "validation",
        data_dir,
        articles,
        max_impressions=args.valid_impressions,
        history_max_len=args.history_max_len,
        batch_size=args.batch_size,
        with_content_sim=args.with_content_sim,
        with_svd_sim=args.with_svd_sim,
        svd_components=args.svd_components,
        with_inview_trend=args.with_inview_trend,
        with_rolling_trend=args.with_rolling_trend,
        with_user_trend=args.with_user_trend,
        with_category_trend=args.with_category_trend,
        with_history_interest=args.with_history_interest,
        with_extended_rolling=args.with_extended_rolling,
        with_impression_context=args.with_impression_context,
        with_log_features=args.with_log_features,
        with_recent_inview=args.with_recent_inview,
        with_transition_features=args.with_transition_features,
        transition_full_history=args.transition_full_history,
        with_click_priors=args.with_click_priors,
        click_priors_full_history=args.click_priors_full_history,
        embedding_sources=embedding_sources,
    )

    train_path = output_dir / "train_ds.parquet"
    valid_path = output_dir / "valid_ds.parquet"
    train_df.to_parquet(train_path, index=False)
    valid_df.to_parquet(valid_path, index=False)

    feature_columns = [
        col
        for col in train_df.columns
        if col not in META_COLUMNS + ["target"]
    ]
    categorical_columns = [col for col in CATEGORICAL_COLUMNS if col in feature_columns]
    data_info = {
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "meta_columns": META_COLUMNS,
        "target_column": "target",
        "train_impressions": args.train_impressions,
        "valid_impressions": args.valid_impressions,
        "history_max_len": args.history_max_len,
        "drop_future_info": args.drop_future_info,
        "with_content_sim": args.with_content_sim,
        "with_svd_sim": args.with_svd_sim,
        "svd_components": args.svd_components,
        "with_inview_trend": args.with_inview_trend,
        "with_rolling_trend": args.with_rolling_trend,
        "with_user_trend": args.with_user_trend,
        "with_category_trend": args.with_category_trend,
        "with_history_interest": args.with_history_interest,
        "with_extended_rolling": args.with_extended_rolling,
        "with_impression_context": args.with_impression_context,
        "with_log_features": args.with_log_features,
        "with_recent_inview": args.with_recent_inview,
        "with_transition_features": args.with_transition_features,
        "transition_full_history": args.transition_full_history,
        "with_click_priors": args.with_click_priors,
        "click_priors_full_history": args.click_priors_full_history,
        "with_contrastive_sim": args.with_contrastive_sim,
        "with_image_sim": args.with_image_sim,
    }
    with open(output_dir / "data_info.json", "w", encoding="utf-8") as fout:
        json.dump(data_info, fout, indent=2)

    print(f"Wrote {train_path}")
    print(f"Wrote {valid_path}")
    print(f"Wrote {output_dir / 'data_info.json'}")


if __name__ == "__main__":
    main()
