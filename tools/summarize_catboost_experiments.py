import argparse
import json
from pathlib import Path


METRIC_COLUMNS = ["AUC", "avgAUC", "MRR", "NDCG@5", "NDCG@10", "sigmoid_logloss"]

REFERENCE_ROWS = [
    {
        "experiment": "EB-NeRD paper CatBoost_D",
        "AUC": 0.8805,
        "avgAUC": None,
        "MRR": 0.7079,
        "NDCG@5": 0.7675,
        "NDCG@10": 0.7789,
        "sigmoid_logloss": None,
        "note": "External hidden/test-style reference; not directly comparable to local validation.",
    },
    {
        "experiment": "EB-NeRD paper Transformer",
        "AUC": 0.8864,
        "avgAUC": None,
        "MRR": 0.7228,
        "NDCG@5": 0.7827,
        "NDCG@10": 0.7910,
        "sigmoid_logloss": None,
        "note": "External hidden/test-style reference; not directly comparable to local validation.",
    },
    {
        "experiment": "RecSys 2024 first place",
        "AUC": 0.8924,
        "avgAUC": None,
        "MRR": 0.7327,
        "NDCG@5": 0.7905,
        "NDCG@10": 0.7985,
        "sigmoid_logloss": None,
        "note": "Leaderboard hidden-test target line.",
    },
]


def format_metric(value):
    if value is None:
        return "-"
    return f"{float(value):.6f}"


def load_local_rows(experiments_dir: Path) -> list[dict]:
    rows = []
    metrics_paths = list(experiments_dir.glob("catboost*/metrics.json"))
    metrics_paths += list(experiments_dir.glob("transformer*/metrics.json"))
    metrics_paths += list(experiments_dir.glob("blend*/metrics.json"))
    for metrics_path in sorted(metrics_paths):
        with open(metrics_path, "r", encoding="utf-8") as fin:
            metrics = json.load(fin)
        row = {"experiment": metrics_path.parent.name, "note": "local validation"}
        for col in METRIC_COLUMNS:
            row[col] = metrics.get(col)
        rows.append(row)
    return rows


def make_markdown(rows: list[dict]) -> str:
    local_rows = [row for row in rows if row["note"] == "local validation"]
    local_rows = sorted(
        local_rows,
        key=lambda row: (
            row.get("NDCG@10") or -1,
            row.get("MRR") or -1,
            row.get("avgAUC") or -1,
        ),
        reverse=True,
    )
    lines = [
        "# Local Ranking Benchmark",
        "",
        "Primary comparison rule: compare local models on the same sampled EB-NeRD validation split with the same ranking metrics. External paper/leaderboard rows are target lines, not direct validation comparisons.",
        "",
        "## Local Experiments",
        "",
        "| Experiment | AUC | avgAUC | MRR | NDCG@5 | NDCG@10 | LogLoss diagnostic |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in local_rows:
        lines.append(
            "| {experiment} | {AUC} | {avgAUC} | {MRR} | {NDCG5} | {NDCG10} | {logloss} |".format(
                experiment=row["experiment"],
                AUC=format_metric(row["AUC"]),
                avgAUC=format_metric(row["avgAUC"]),
                MRR=format_metric(row["MRR"]),
                NDCG5=format_metric(row["NDCG@5"]),
                NDCG10=format_metric(row["NDCG@10"]),
                logloss=format_metric(row["sigmoid_logloss"]),
            )
        )

    lines += [
        "",
        "## External Target Lines",
        "",
        "| Reference | AUC | MRR | NDCG@5 | NDCG@10 | Note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in REFERENCE_ROWS:
        lines.append(
            "| {experiment} | {AUC} | {MRR} | {NDCG5} | {NDCG10} | {note} |".format(
                experiment=row["experiment"],
                AUC=format_metric(row["AUC"]),
                MRR=format_metric(row["MRR"]),
                NDCG5=format_metric(row["NDCG@5"]),
                NDCG10=format_metric(row["NDCG@10"]),
                note=row["note"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Summarize local ranking experiment metrics.")
    parser.add_argument("--experiments-dir", default="experiments")
    parser.add_argument("--output", default="reports/catboost_local_benchmark.md")
    args = parser.parse_args()

    experiments_dir = Path(args.experiments_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_local_rows(experiments_dir)
    output_path.write_text(make_markdown(rows + REFERENCE_ROWS), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
