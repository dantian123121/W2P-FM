import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from dataset import DatasetStore
from engine import fit, run_epoch
from model import build_model, load_checkpoint


ROOT = Path(__file__).resolve().parent
SCALES = {6: 24, 24: 72, 168: 72}


def parse_args():
    parser = argparse.ArgumentParser(description="W2P-FM cached dataset example")
    parser.add_argument("--mode", choices=("test", "train"), default="test")
    parser.add_argument("--task", choices=("point", "quantile"), default="point")
    parser.add_argument("--config", type=Path, default=ROOT / "model_config.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoint.pt")
    parser.add_argument("--normalization", type=Path, default=ROOT / "normalization.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--data_regions", nargs="*", default=[])
    parser.add_argument("--ZS_data_regions", nargs="*", default=[])
    parser.add_argument("--horizons", nargs="+", type=int, choices=tuple(SCALES))
    parser.add_argument("--nwp_sources", nargs="+", choices=("gfs", "ec", "zktj"), default=["gfs", "ec", "zktj"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--init", choices=("pretrained", "scratch"), default="pretrained")
    parser.add_argument("--finetune", choices=("all", "head"), default="all")
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "train" and not args.data_regions:
        raise ValueError("Training requires at least one dataset in --data_regions.")
    if args.mode == "test" and args.init != "pretrained":
        raise ValueError("Testing requires a trained checkpoint.")
    if args.finetune == "head" and not (args.mode == "train" and args.task == "quantile" and args.init == "pretrained"):
        raise ValueError("Head-only adaptation requires quantile training from the point checkpoint.")
    if args.threads < 1 or args.workers < 0:
        raise ValueError("Invalid thread or worker count.")
    if not math.isfinite(args.train_fraction) or not 0 < args.train_fraction <= 1:
        raise ValueError("train_fraction must be finite and in (0, 1].")
    batch_size = args.batch_size if args.batch_size is not None else (1024 if args.mode == "train" else 32)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if len(set(args.nwp_sources)) != len(args.nwp_sources):
        raise ValueError("Duplicate NWP source.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU or a single CUDA device is supported.")
    config = json.loads(args.config.read_text(encoding="ascii"))
    horizons = args.horizons if args.horizons is not None else ([6] if args.mode == "test" else config["prediction_len"])
    if len(set(horizons)) != len(horizons):
        raise ValueError("Duplicate horizon.")
    horizons = sorted(horizons)
    if args.mode == "train" and args.init == "scratch":
        config["history_len"] = [SCALES[horizon] for horizon in horizons]
        config["prediction_len"] = horizons
    configured_scales = dict(zip(config["prediction_len"], config["history_len"], strict=True))
    if any(configured_scales.get(horizon) != SCALES[horizon] for horizon in horizons):
        raise ValueError("Requested horizon is incompatible with the model configuration.")
    store = DatasetStore(
        args.data, args.normalization, args.data_regions, args.ZS_data_regions,
        train_fraction=args.train_fraction,
        max_history_len=max(config["history_len"]),
        max_prediction_len=max(config["prediction_len"]),
    )
    model = build_model(config, task=args.task).to(device)
    if args.init == "pretrained":
        adaptation = "quantile" if args.mode == "train" and args.task == "quantile" else None
        load_checkpoint(model, args.checkpoint, adaptation=adaptation)
        if args.finetune == "head":
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name in {"pre_layer.weight", "pre_layer.bias"})
            trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
            if trainable != {"pre_layer.weight", "pre_layer.bias"}:
                raise ValueError("Unexpected quantile head parameter names.")
    source_mask = tuple(int(source in args.nwp_sources) for source in ("gfs", "ec", "zktj"))

    def loader(mode, horizon):
        dataset = store.dataset(mode, SCALES[horizon], horizon)
        if len(dataset) == 0:
            raise ValueError(f"No effective samples for {mode}, horizon={horizon}.")
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=args.workers)

    if args.mode == "train":
        train_sets, validation_sets = [], []
        for horizon in horizons:
            training = store.dataset("train", SCALES[horizon], horizon)
            validation = store.dataset("val", SCALES[horizon], horizon)
            if len(training) == 0 or len(validation) == 0:
                raise ValueError(f"Empty training or validation set at horizon={horizon}.")
            train_sets.append(training)
            validation_sets.append(validation)
        training_loader = DataLoader(ConcatDataset(train_sets), batch_size=batch_size, shuffle=True, num_workers=args.workers)
        validation_loader = DataLoader(ConcatDataset(validation_sets), batch_size=batch_size, shuffle=False, num_workers=args.workers)
        output = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = fit(model, training_loader, validation_loader, output, device, args.task,
                     args.epochs, args.learning_rate, args.patience, source_mask)
        (output / "model_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
        print(json.dumps({"training": result}, allow_nan=False), flush=True)
    results = []
    for mode, regions in (("test_time", args.data_regions), ("test_station", args.ZS_data_regions)):
        if not regions:
            continue
        for horizon in horizons:
            result = run_epoch(model, loader(mode, horizon), device, args.task, source_mask=source_mask,
                               station_equal=mode == "test_station" and args.task == "point", report_datasets=True)
            row = {"split": mode, "history": SCALES[horizon], "horizon": horizon, **result}
            results.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not results:
        raise ValueError("No datasets were selected for evaluation.")
    if args.mode == "train":
        (output / "test_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
