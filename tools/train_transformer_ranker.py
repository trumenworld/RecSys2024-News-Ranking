import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from train_catboost_ranker import ranking_metrics


MASKED_SCORE_VALUE = -1e4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data_info(dataset_dir: Path) -> dict:
    with open(dataset_dir / "data_info.json", "r", encoding="utf-8") as fin:
        return json.load(fin)


def read_frame(path: Path, feature_columns: list[str], categorical_columns: list[str]) -> pd.DataFrame:
    columns = ["impression_id", "article", "target", "candidate_position"] + feature_columns
    columns = list(dict.fromkeys(columns))
    frame = pd.read_parquet(path, columns=columns)
    frame = frame.sort_values(["impression_id", "candidate_position"]).reset_index(drop=True)
    for col in categorical_columns:
        if col in frame.columns:
            frame[col] = frame[col].astype("object").where(frame[col].notna(), "missing").astype(str)
    return frame


def build_category_maps(train_df: pd.DataFrame, categorical_columns: list[str]) -> dict[str, dict[str, int]]:
    maps = {}
    for col in categorical_columns:
        values = train_df[col].astype(str).fillna("missing").unique().tolist()
        maps[col] = {value: idx + 1 for idx, value in enumerate(values)}
    return maps


def encode_categoricals(
    frame: pd.DataFrame,
    categorical_columns: list[str],
    category_maps: dict[str, dict[str, int]],
) -> np.ndarray:
    arrays = []
    for col in categorical_columns:
        mapping = category_maps[col]
        arrays.append(frame[col].astype(str).map(mapping).fillna(0).astype("int64").to_numpy())
    if not arrays:
        return np.zeros((len(frame), 0), dtype="int64")
    return np.stack(arrays, axis=1)


def normalize_numeric(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    numeric_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, dict]:
    train_numeric = train_df[numeric_columns].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    valid_numeric = valid_df[numeric_columns].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    means = train_numeric.mean(axis=0).fillna(0.0)
    stds = train_numeric.std(axis=0).replace(0, np.nan).fillna(1.0)
    train_values = ((train_numeric.fillna(means) - means) / stds).astype("float32").to_numpy()
    valid_values = ((valid_numeric.fillna(means) - means) / stds).astype("float32").to_numpy()
    stats = {
        "numeric_columns": numeric_columns,
        "mean": means.to_dict(),
        "std": stds.to_dict(),
    }
    return train_values, valid_values, stats


def group_slices(impression_ids: np.ndarray, max_groups: int | None = None) -> list[tuple[int, int]]:
    boundaries = np.flatnonzero(impression_ids[1:] != impression_ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(impression_ids)]
    slices = list(zip(starts.tolist(), ends.tolist()))
    if max_groups is not None:
        slices = slices[:max_groups]
    return slices


class ImpressionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        numeric_values: np.ndarray,
        categorical_values: np.ndarray,
        max_groups: int | None = None,
    ):
        self.frame = frame
        self.numeric_values = numeric_values
        self.categorical_values = categorical_values
        self.labels = frame["target"].astype("float32").to_numpy()
        self.impression_ids = frame["impression_id"].to_numpy()
        self.articles = frame["article"].to_numpy()
        self.slices = group_slices(self.impression_ids, max_groups=max_groups)

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, index: int) -> dict:
        start, end = self.slices[index]
        return {
            "numeric": self.numeric_values[start:end],
            "categorical": self.categorical_values[start:end],
            "label": self.labels[start:end],
            "impression_id": self.impression_ids[start:end],
            "article": self.articles[start:end],
        }


def collate_impressions(batch: list[dict]) -> dict:
    batch_size = len(batch)
    max_len = max(item["numeric"].shape[0] for item in batch)
    numeric_dim = batch[0]["numeric"].shape[1]
    categorical_dim = batch[0]["categorical"].shape[1]

    numeric = np.zeros((batch_size, max_len, numeric_dim), dtype="float32")
    categorical = np.zeros((batch_size, max_len, categorical_dim), dtype="int64")
    labels = np.zeros((batch_size, max_len), dtype="float32")
    mask = np.zeros((batch_size, max_len), dtype="bool")
    impression_ids = []
    articles = []

    for row, item in enumerate(batch):
        length = item["numeric"].shape[0]
        numeric[row, :length] = item["numeric"]
        if categorical_dim:
            categorical[row, :length] = item["categorical"]
        labels[row, :length] = item["label"]
        mask[row, :length] = True
        impression_ids.append(item["impression_id"])
        articles.append(item["article"])

    return {
        "numeric": torch.from_numpy(numeric),
        "categorical": torch.from_numpy(categorical),
        "label": torch.from_numpy(labels),
        "mask": torch.from_numpy(mask),
        "impression_id": impression_ids,
        "article": articles,
    }


class CandidateSetTransformer(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        category_cardinalities: list[int],
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        max_positions: int = 128,
    ):
        super().__init__()
        self.numeric_projection = nn.Sequential(
            nn.LayerNorm(numeric_dim),
            nn.Linear(numeric_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.category_embeddings = nn.ModuleList(
            [nn.Embedding(cardinality + 1, d_model, padding_idx=0) for cardinality in category_cardinalities]
        )
        self.category_norm = nn.LayerNorm(d_model)
        self.position_embedding = nn.Embedding(max_positions, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.scorer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.numeric_projection(numeric)
        if len(self.category_embeddings):
            cat_hidden = 0
            for idx, embedding in enumerate(self.category_embeddings):
                cat_hidden = cat_hidden + embedding(categorical[:, :, idx])
            hidden = hidden + self.category_norm(cat_hidden / math.sqrt(len(self.category_embeddings)))
        positions = torch.arange(hidden.shape[1], device=hidden.device).clamp(max=self.position_embedding.num_embeddings - 1)
        hidden = hidden + self.position_embedding(positions).unsqueeze(0)
        encoded = self.encoder(hidden, src_key_padding_mask=~mask)
        scores = self.scorer(encoded).squeeze(-1)
        return scores.masked_fill(~mask, MASKED_SCORE_VALUE)


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    scores = scores.masked_fill(~mask, MASKED_SCORE_VALUE)
    labels = labels * mask.float()
    positive_counts = labels.sum(dim=1, keepdim=True)
    valid_groups = positive_counts.squeeze(1) > 0
    if not valid_groups.any():
        return scores.sum() * 0.0
    target_distribution = labels[valid_groups] / positive_counts[valid_groups].clamp_min(1.0)
    log_probs = torch.log_softmax(scores[valid_groups], dim=1)
    return -(target_distribution * log_probs).sum(dim=1).mean()


def bce_loss(scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    raw_loss = nn.functional.binary_cross_entropy_with_logits(
        scores.masked_fill(~mask, 0.0),
        labels,
        reduction="none",
    )
    return (raw_loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    bce_weight: float,
    amp: bool,
) -> float:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    total_loss = 0.0
    total_groups = 0
    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        numeric = batch["numeric"].to(device, non_blocking=True)
        categorical = batch["categorical"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            scores = model(numeric, categorical, mask)
            loss = listwise_loss(scores, labels, mask)
            if bce_weight > 0:
                loss = loss + bce_weight * bce_loss(scores, labels, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        batch_groups = numeric.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_groups
        total_groups += batch_groups
        progress.set_postfix(loss=total_loss / max(total_groups, 1))
    return total_loss / max(total_groups, 1)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="predict", leave=False):
        numeric = batch["numeric"].to(device, non_blocking=True)
        categorical = batch["categorical"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            scores = model(numeric, categorical, mask)
        scores_np = scores.detach().cpu().numpy()
        mask_np = batch["mask"].numpy()
        for row_idx in range(scores_np.shape[0]):
            valid_len = int(mask_np[row_idx].sum())
            for impression_id, article, score in zip(
                batch["impression_id"][row_idx][:valid_len],
                batch["article"][row_idx][:valid_len],
                scores_np[row_idx, :valid_len],
            ):
                rows.append(
                    {
                        "impression_id": impression_id,
                        "article": article,
                        "prediction_score": float(score),
                    }
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train a lightweight candidate-set Transformer ranker.")
    parser.add_argument("--dataset-dir", default="data/catboost_20k_firstplace_v1")
    parser.add_argument("--output-dir", default="experiments/transformer_ranker_20k")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-train-groups", type=int)
    parser.add_argument("--max-valid-groups", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = not args.no_amp
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_info = load_data_info(dataset_dir)
    feature_columns = data_info["feature_columns"]
    categorical_columns = data_info["categorical_columns"]
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]

    train_df = read_frame(dataset_dir / "train_ds.parquet", feature_columns, categorical_columns)
    valid_df = read_frame(dataset_dir / "valid_ds.parquet", feature_columns, categorical_columns)
    category_maps = build_category_maps(train_df, categorical_columns)
    train_cats = encode_categoricals(train_df, categorical_columns, category_maps)
    valid_cats = encode_categoricals(valid_df, categorical_columns, category_maps)
    train_numeric, valid_numeric, numeric_stats = normalize_numeric(train_df, valid_df, numeric_columns)

    train_dataset = ImpressionDataset(train_df, train_numeric, train_cats, max_groups=args.max_train_groups)
    valid_dataset = ImpressionDataset(valid_df, valid_numeric, valid_cats, max_groups=args.max_valid_groups)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_impressions,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_impressions,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    category_cardinalities = [len(category_maps[col]) for col in categorical_columns]
    model = CandidateSetTransformer(
        numeric_dim=len(numeric_columns),
        category_cardinalities=category_cardinalities,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "args": vars(args),
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "category_cardinalities": dict(zip(categorical_columns, category_cardinalities)),
        "numeric_stats": numeric_stats,
        "train_groups": len(train_dataset),
        "valid_groups": len(valid_dataset),
        "train_rows": len(train_df),
        "valid_rows": len(valid_df),
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as fout:
        json.dump(config, fout, indent=2)

    print(f"Training groups: {len(train_dataset):,}; validation groups: {len(valid_dataset):,}")
    print(f"Numeric features: {len(numeric_columns)}; categorical features: {len(categorical_columns)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_metrics = None
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            bce_weight=args.bce_weight,
            amp=amp,
        )
        prediction_df = predict(model, valid_loader, device=device, amp=amp)
        eval_df = valid_df[["impression_id", "article", "target"]].merge(
            prediction_df,
            on=["impression_id", "article"],
            how="left",
        )
        eval_df["prediction_score"] = eval_df["prediction_score"].fillna(-1e9)
        scores = eval_df["prediction_score"].to_numpy()
        eval_df["prediction_prob"] = 1.0 / (1.0 + np.exp(-np.clip(scores, -40, 40)))
        metrics = ranking_metrics(eval_df)
        metrics["epoch"] = epoch
        metrics["train_loss"] = loss
        history.append(metrics)
        print(json.dumps(metrics, indent=2))
        if best_metrics is None or metrics["NDCG@10"] > best_metrics["NDCG@10"]:
            best_metrics = metrics
            torch.save(model.state_dict(), output_dir / "model.pt")
            eval_df[["impression_id", "article", "target", "prediction_score", "prediction_prob"]].to_parquet(
                output_dir / "valid_predictions.parquet",
                index=False,
            )
            with open(output_dir / "metrics.json", "w", encoding="utf-8") as fout:
                json.dump(best_metrics, fout, indent=2)
            print(f"Saved best model at epoch {epoch}")

    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
