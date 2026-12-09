"""Команды: inspect, train, predict, validate."""

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Avito i2i recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Show schemas, sizes and event time range")
    inspect.add_argument("--data-dir", type=Path, default=Path("data"))
    train = sub.add_parser("train", help="Temporal validation, ranker training and final index")
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--cutoff-us", type=int, default=0)
    train.add_argument("--train-queries", type=int, default=200_000)
    train.add_argument("--valid-queries", type=int, default=20_000)
    train.add_argument("--iterations", type=int, default=250)
    train.add_argument("--lookback-days", type=int, default=7)
    train.add_argument("--max-user-items", type=int, default=40)
    train.add_argument("--threads", type=int, default=8)
    train.add_argument("--seed", type=int, default=42)
    predict = sub.add_parser("predict", help="Write request_id,item_ids CSV")
    predict.add_argument("--model-dir", type=Path, default=Path("artifacts/final"))
    predict.add_argument("--requests", type=Path, default=Path("data/requests.parquet"))
    predict.add_argument("--output", type=Path, default=Path("outputs/answer.csv"))
    predict.add_argument("--batch-size", type=int, default=1000)
    predict.add_argument("--threads", type=int, default=8)
    validate = sub.add_parser("validate", help="Check CSV against original data independently")
    validate.add_argument("--answer", type=Path, default=Path("outputs/answer.csv"))
    validate.add_argument("--requests", type=Path, default=Path("data/requests.parquet"))
    validate.add_argument("--data-dir", type=Path, default=Path("data"))
    validate.add_argument("--cutoff-us", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "inspect":
        import pyarrow.parquet as pq
        from .data import time_bounds
        result = {file.name: {"rows": pq.ParquetFile(file).metadata.num_rows,
                             "bytes": file.stat().st_size,
                             "schema": str(pq.ParquetFile(file).schema_arrow)}
                  for file in sorted(args.data_dir.glob("*.parquet"))}
        result["history_range_us"] = time_bounds(args.data_dir / "history.parquet")
    elif args.command == "train":
        from .pipeline import train
        result = train(args.data_dir, args.output_dir, args.cutoff_us, args.train_queries,
                       args.valid_queries, args.iterations, args.lookback_days,
                       args.max_user_items, args.threads, args.seed)
    elif args.command == "predict":
        from .pipeline import predict
        result = predict(args.model_dir, args.requests, args.output, args.batch_size, args.threads)
    else:
        from .validate import validate_answer
        result = validate_answer(args.answer, args.requests, args.data_dir / "catalog.parquet",
                                 args.data_dir / "history.parquet", args.cutoff_us)
    print(json.dumps(result, ensure_ascii=False, indent=2))
