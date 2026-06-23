import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def require_catboost():
    try:
        from catboost import CatBoostRanker, Pool
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "CatBoost is not installed in this Python environment. "
            "Install it with: python -m pip install catboost"
        ) from exc
    return CatBoostRanker, Pool


def dcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    order = np.argsort(-scores)[:k]
    gains = labels[order]
    discounts = np.log2(np.arange(2, len(order) + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    ideal = np.sort(labels)[::-1][:k]
    if ideal.sum() == 0:
        return np.nan
    ideal_dcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg_at_k(labels, scores, k) / ideal_dcg


def reciprocal_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    clicked_positions = np.where(labels[order] > 0)[0]
    if len(clicked_positions) == 0:
        return np.nan
    return 1.0 / float(clicked_positions[0] + 1)


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40, 40)
    return 1.0 / (1.0 + np.exp(-values))


def ranking_metrics(
    df: pd.DataFrame,
    label_col: str = "target",
    score_col: str = "prediction_score",
    prob_col: str = "prediction_prob",
) -> dict[str, float]:
    labels = df[label_col].to_numpy()
    scores = df[score_col].to_numpy()
    probs = df[prob_col].to_numpy()
    metrics = {}
    metrics["sigmoid_logloss"] = float(log_loss(labels, np.clip(probs, 1e-7, 1 - 1e-7)))
    metrics["AUC"] = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan")

    group_auc = []
    mrr = []
    ndcg5 = []
    ndcg10 = []
    for _, group in df.groupby("impression_id", sort=False):
        y = group[label_col].to_numpy()
        p = group[score_col].to_numpy()
        if len(np.unique(y)) == 2:
            group_auc.append(roc_auc_score(y, p))
        mrr.append(reciprocal_rank(y, p))
        ndcg5.append(ndcg_at_k(y, p, 5))
        ndcg10.append(ndcg_at_k(y, p, 10))

    metrics["avgAUC"] = float(np.nanmean(group_auc))
    metrics["MRR"] = float(np.nanmean(mrr))
    metrics["NDCG@5"] = float(np.nanmean(ndcg5))
    metrics["NDCG@10"] = float(np.nanmean(ndcg10))
    return metrics


def load_params(path: Path | None) -> dict:
    if path is None:
        return {
            "iterations": 300,
            "learning_rate": 0.05,
            "depth": 6,
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10",
            "random_seed": 2024,
            "allow_writing_files": False,
        }
    with open(path, "r", encoding="utf-8") as fin:
        return json.load(fin)


def prepare_frame(path: Path, feature_columns: list[str], categorical_columns: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.sort_values(["impression_id", "candidate_position"]).reset_index(drop=True)
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype("object").where(df[col].notna(), "missing").astype(str)
    for col in feature_columns:
        if col not in categorical_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def main():
    parser = argparse.ArgumentParser(description="Train CatBoostRanker on the local EB-NeRD tabular dataset.")
    parser.add_argument("--dataset-dir", default="data/catboost_local")
    parser.add_argument("--params", default="config/catboost_ranker_local.json")
    parser.add_argument("--output-dir", default="experiments/catboost_ranker_local")
    parser.add_argument("--verbose", type=int, default=50)
    args = parser.parse_args()

    CatBoostRanker, Pool = require_catboost()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "data_info.json", "r", encoding="utf-8") as fin:
        data_info = json.load(fin)
    feature_columns = data_info["feature_columns"]
    categorical_columns = data_info["categorical_columns"]

    train_df = prepare_frame(dataset_dir / "train_ds.parquet", feature_columns, categorical_columns)
    valid_df = prepare_frame(dataset_dir / "valid_ds.parquet", feature_columns, categorical_columns)

    params = load_params(Path(args.params) if args.params else None)
    print(f"Training CatBoostRanker with {len(feature_columns)} features")
    print(f"Categorical features: {categorical_columns}")
    print(f"Params: {params}")

    train_pool = Pool(
        train_df[feature_columns],
        train_df["target"],
        group_id=train_df["impression_id"],
        cat_features=categorical_columns,
    )
    valid_pool = Pool(
        valid_df[feature_columns],
        valid_df["target"],
        group_id=valid_df["impression_id"],
        cat_features=categorical_columns,
    )

    model = CatBoostRanker(**params)
    model.fit(train_pool, eval_set=valid_pool, verbose=args.verbose, use_best_model=True)

    prediction_score = model.predict(valid_pool)
    prediction_frame = pd.DataFrame(
        {
            "prediction_score": prediction_score,
            "prediction_prob": sigmoid(prediction_score),
        },
        index=valid_df.index,
    )
    valid_df = pd.concat([valid_df, prediction_frame], axis=1)
    metrics = ranking_metrics(valid_df)
    print(json.dumps(metrics, indent=2))

    model.save_model(output_dir / "model.cbm")
    valid_df[["impression_id", "article", "target", "prediction_score", "prediction_prob"]].to_parquet(
        output_dir / "valid_predictions.parquet",
        index=False,
    )
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as fout:
        json.dump(metrics, fout, indent=2)

    importances = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.get_feature_importance(train_pool),
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv(output_dir / "feature_importance.csv", index=False)
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
