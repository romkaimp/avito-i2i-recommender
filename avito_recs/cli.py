"""Команды: inspect, train, predict, validate."""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Avito i2i recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Show schemas, sizes and event time range")
    inspect.add_argument("--data-dir", type=Path, default=Path("data"))
    train = sub.add_parser("train", help="Temporal validation, ranker training and final index")
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument("--output-dir", type=Path, default=Path("artifacts/v3"))
    train.add_argument("--cutoff-us", type=int, default=0)
    train.add_argument("--device", choices=["GPU", "CPU"], default="CPU")
    train.add_argument("--days", type=int, default=14)
    train.add_argument("--iterations", type=int, default=2000)
    train.add_argument("--workers", type=int, default=1)
    predict = sub.add_parser("predict", help="Write request_id,item_ids CSV")
    predict.add_argument("--model-dir", type=Path, default=Path("artifacts/v3"))
    predict.add_argument("--requests", type=Path, default=Path("data/requests.parquet"))
    predict.add_argument("--output", type=Path, default=Path("outputs/answer.csv"))
    predict.add_argument("--batch-size", type=int, default=512)
    predict.add_argument("--workers", type=int, default=1)
    validate = sub.add_parser("validate", help="Check CSV against original data independently")
    validate.add_argument("--answer", type=Path, default=Path("outputs/answer.csv"))
    validate.add_argument("--requests", type=Path, default=Path("data/requests.parquet"))
    validate.add_argument("--data-dir", type=Path, default=Path("data"))
    validate.add_argument("--cutoff-us", type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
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
        result = train(args.data_dir, args.output_dir, args.cutoff_us, args.days,
                       args.iterations, args.device, args.workers)
    elif args.command == "predict":
        from .inference import predict
        result = predict(args.model_dir, args.requests, args.output, args.workers, args.batch_size)
    else:
        from .validate import validate_answer
        result = validate_answer(args.answer, args.requests, args.data_dir / "catalog.parquet",
                                 args.data_dir / "history.parquet", args.cutoff_us)
    print(json.dumps(result, ensure_ascii=False, indent=2))
