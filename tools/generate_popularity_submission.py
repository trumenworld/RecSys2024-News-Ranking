import argparse
import math
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq


def build_article_scores(article_path):
    table = pq.read_table(
        article_path,
        columns=["article_id", "total_pageviews", "total_inviews", "total_read_time"],
    )
    ids = table["article_id"].to_pylist()
    pageviews = table["total_pageviews"].to_pylist()
    inviews = table["total_inviews"].to_pylist()
    read_time = table["total_read_time"].to_pylist()

    scores = {}
    for article_id, pv, iv, rt in zip(ids, pageviews, inviews, read_time):
        pv = 0.0 if pv is None else float(pv)
        iv = 0.0 if iv is None else float(iv)
        rt = 0.0 if rt is None else float(rt)
        scores[int(article_id)] = (
            math.log1p(pv)
            + 0.25 * math.log1p(iv)
            + 0.05 * math.log1p(rt)
        )
    return scores


def ranks_for_candidates(candidate_ids, scores):
    order = sorted(
        range(len(candidate_ids)),
        key=lambda i: (-scores.get(int(candidate_ids[i]), 0.0), i),
    )
    ranks = [0] * len(candidate_ids)
    for rank, pos in enumerate(order, start=1):
        ranks[pos] = rank
    return ranks


def generate_predictions(test_behavior_path, article_scores, output_txt, batch_size, max_rows=None):
    parquet = pq.ParquetFile(test_behavior_path)
    rows = 0
    with open(output_txt, "w", encoding="utf-8", newline="\n") as fout:
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=["impression_id", "article_ids_inview"],
        ):
            impression_ids = batch.column("impression_id").to_pylist()
            candidate_lists = batch.column("article_ids_inview").to_pylist()
            for impression_id, candidate_ids in zip(impression_ids, candidate_lists):
                if max_rows is not None and rows >= max_rows:
                    return rows
                ranks = ranks_for_candidates(candidate_ids, article_scores)
                fout.write(f"{impression_id} [{','.join(map(str, ranks))}]\n")
                rows += 1
            if rows % 1_000_000 < batch_size:
                print(f"Processed {rows:,} impressions")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/Ebnerd")
    parser.add_argument("--name", default="popularity_future_info")
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    article_path = data_dir / "articles.parquet"
    test_behavior_path = data_dir / "test" / "behaviors.parquet"
    output_dir = Path("submit") / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_txt = output_dir / "predictions.txt"

    print(f"Loading article scores from {article_path}...")
    article_scores = build_article_scores(article_path)
    print(f"Loaded {len(article_scores):,} article scores")

    print(f"Generating predictions from {test_behavior_path}...")
    rows = generate_predictions(
        test_behavior_path,
        article_scores,
        output_txt,
        args.batch_size,
        max_rows=args.max_rows,
    )
    print(f"Wrote {rows:,} prediction rows to {output_txt}")

    zip_base = Path("submit") / args.name
    zip_path = shutil.make_archive(str(zip_base), "zip", output_dir, "predictions.txt")
    print(f"Created {zip_path}")


if __name__ == "__main__":
    main()
