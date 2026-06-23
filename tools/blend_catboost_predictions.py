import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_catboost_ranker import ranking_metrics, sigmoid


def load_prediction(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    required = ["impression_id", "article", "target", "prediction_score"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df = df[required].copy()
    df = df.sort_values(["impression_id", "article"]).reset_index(drop=True)
    df = df.rename(columns={"prediction_score": name})
    return df


def normalized_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0)
    std = values.std()
    if not std or np.isnan(std):
        return values * 0
    return (values - values.mean()) / std


def add_rank_score(df: pd.DataFrame, score_col: str, out_col: str) -> pd.DataFrame:
    df[out_col] = (
        df.groupby("impression_id", sort=False)[score_col]
        .rank(ascending=True, method="average", pct=True)
        .astype("float32")
    )
    return df


def integer_simplex(n_models: int, parts: int):
    if n_models == 1:
        yield (parts,)
        return
    for first in range(parts + 1):
        for rest in integer_simplex(n_models - 1, parts - first):
            yield (first,) + rest


def make_weight_grid(n_models: int, step: float):
    parts = int(round(1.0 / step))
    for weights in integer_simplex(n_models, parts):
        if sum(weights) == 0:
            continue
        yield np.asarray(weights, dtype="float64") / parts


def make_local_weight_grid(center: np.ndarray, radius: float, step: float):
    n_models = len(center)
    parts = int(round(1.0 / step))
    seen = set()
    for weights in integer_simplex(n_models, parts):
        candidate = np.asarray(weights, dtype="float64") / parts
        if np.max(np.abs(candidate - center)) > radius + 1e-12:
            continue
        key = tuple(np.round(candidate, 12))
        if key in seen:
            continue
        seen.add(key)
        yield candidate


def parse_center(value: str, n_models: int) -> np.ndarray:
    weights = np.asarray([float(item) for item in value.split(",")], dtype="float64")
    if len(weights) != n_models:
        raise ValueError(f"--center has {len(weights)} weights, expected {n_models}")
    total = weights.sum()
    if total <= 0:
        raise ValueError("--center weights must sum to a positive value")
    return weights / total


def build_blend_score(score_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return score_matrix @ weights


def build_group_slices(impression_ids: np.ndarray) -> list[tuple[int, int]]:
    if len(impression_ids) == 0:
        return []
    boundaries = np.flatnonzero(impression_ids[1:] != impression_ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(impression_ids)]
    return list(zip(starts, ends))


def binary_auc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(labels.sum())
    n_total = len(labels)
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(scores)
    ranks = np.empty(n_total, dtype="float64")
    ranks[order] = np.arange(1, n_total + 1)
    pos_rank_sum = ranks[labels > 0].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_group_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    group_slices: list[tuple[int, int]],
    compute_avgauc: bool = False,
) -> dict[str, float]:
    aucs = []
    mrrs = []
    ndcg5 = []
    ndcg10 = []
    for start, end in group_slices:
        y = labels[start:end]
        p = scores[start:end]
        if len(y) == 0:
            continue
        if compute_avgauc:
            auc = binary_auc_from_scores(y, p)
            if not np.isnan(auc):
                aucs.append(auc)

        order = np.argsort(-p)
        ranked = y[order]
        positives = np.flatnonzero(ranked > 0)
        if len(positives):
            mrrs.append(1.0 / float(positives[0] + 1))

        ideal = np.sort(y)[::-1]
        for k, collector in [(5, ndcg5), (10, ndcg10)]:
            ideal_k = ideal[:k]
            if ideal_k.sum() == 0:
                continue
            ranked_k = ranked[:k]
            discounts = np.log2(np.arange(2, len(ranked_k) + 2))
            dcg = float(np.sum(ranked_k / discounts))
            ideal_discounts = np.log2(np.arange(2, len(ideal_k) + 2))
            ideal_dcg = float(np.sum(ideal_k / ideal_discounts))
            collector.append(dcg / ideal_dcg)

    return {
        "avgAUC": float(np.nanmean(aucs)) if compute_avgauc else float("nan"),
        "MRR": float(np.nanmean(mrrs)),
        "NDCG@5": float(np.nanmean(ndcg5)),
        "NDCG@10": float(np.nanmean(ndcg10)),
    }


def main():
    parser = argparse.ArgumentParser(description="Blend validation predictions from multiple ranker runs.")
    parser.add_argument("--prediction", action="append", required=True, help="name=path/to/valid_predictions.parquet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["raw", "zscore", "rank"], default="rank")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--center", help="Comma-separated center weights for local grid search, e.g. 0.8,0.15,0.05")
    parser.add_argument("--radius", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--search-avgauc", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    model_names = []
    for item in args.prediction:
        if "=" not in item:
            raise ValueError("--prediction must use name=path format")
        name, path_str = item.split("=", 1)
        model_names.append(name)
        frames.append(load_prediction(Path(path_str), name))

    base = frames[0]
    merged = base.copy()
    for frame, name in zip(frames[1:], model_names[1:]):
        key_cols = ["impression_id", "article", "target"]
        if not merged[key_cols].equals(frame[key_cols]):
            raise ValueError(f"Prediction rows are not aligned for {name}")
        merged[name] = frame[name]

    score_cols = []
    for name in model_names:
        if args.mode == "raw":
            score_col = f"{name}_raw"
            merged[score_col] = merged[name]
        elif args.mode == "zscore":
            score_col = f"{name}_zscore"
            merged[score_col] = normalized_score(merged[name])
        else:
            score_col = f"{name}_rank"
            merged = add_rank_score(merged, name, score_col)
        score_cols.append(score_col)

    score_matrix = merged[score_cols].to_numpy(dtype="float64")
    labels = merged["target"].to_numpy(dtype="int8")
    group_slices = build_group_slices(merged["impression_id"].to_numpy())
    if args.center:
        center = parse_center(args.center, len(score_cols))
        weight_grid = make_local_weight_grid(center, args.radius, args.step)
    else:
        weight_grid = make_weight_grid(len(score_cols), args.step)
    results = []
    best = None
    for weights in weight_grid:
        blend_score = build_blend_score(score_matrix, weights)
        metrics = fast_group_metrics(labels, blend_score, group_slices, compute_avgauc=args.search_avgauc)
        row = {f"weight_{name}": float(weight) for name, weight in zip(model_names, weights)}
        row.update(metrics)
        results.append(row)
        if best is None or metrics["NDCG@10"] > best["NDCG@10"]:
            best = row
    if best is None:
        raise SystemExit("No weight candidates were generated; check --center/--radius/--step.")

    results_df = pd.DataFrame(results).sort_values(
        ["NDCG@10", "MRR", "avgAUC"],
        ascending=False,
    )
    results_df.to_csv(output_dir / "blend_search.csv", index=False)

    best_weights = np.asarray([best[f"weight_{name}"] for name in model_names], dtype="float64")
    merged["prediction_score"] = build_blend_score(score_matrix, best_weights)
    merged["prediction_prob"] = sigmoid(merged["prediction_score"].to_numpy())
    blended_predictions = merged[["impression_id", "article", "target", "prediction_score", "prediction_prob"]]
    blended_predictions.to_parquet(output_dir / "valid_predictions.parquet", index=False)

    full_metrics = ranking_metrics(blended_predictions)
    best.update(full_metrics)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as fout:
        json.dump(best, fout, indent=2)
    with open(output_dir / "blend_config.json", "w", encoding="utf-8") as fout:
        json.dump(
            {
                "mode": args.mode,
                "step": args.step,
                "models": model_names,
                "score_columns": score_cols,
                "best_weights": {name: float(weight) for name, weight in zip(model_names, best_weights)},
            },
            fout,
            indent=2,
        )

    print(json.dumps(best, indent=2))
    print("Top blends:")
    print(results_df.head(args.top_k).to_string(index=False))
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
