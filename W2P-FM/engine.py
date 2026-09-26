import json
import math
import time
from pathlib import Path

import torch

from metrics import MetricState, point_loss, quantile_loss


def unpack_batch(batch, device, source_mask=(1, 1, 1)):
    (
        history, targets, era5, gfs, ec, zktj, nwp_mask, info,
        padding, dataset_id, metadata, static, satellite, alphaearth,
    ) = batch
    inputs = [history, era5, gfs, ec, zktj, nwp_mask, static, satellite, alphaearth]
    inputs = [value.to(device) for value in inputs]
    source_mask = inputs[5].new_tensor(source_mask).view(1, 3)
    inputs[5] = inputs[5] * source_mask
    for index in range(3):
        inputs[index + 2] = inputs[index + 2] * source_mask[:, index:index + 1, None]
    sample_mask = (info.to(device) != 0).to(torch.float32)
    return inputs, targets.to(device), sample_mask, padding.to(device)


def run_epoch(model, loader, device="cpu", task="point", optimizer=None, source_mask=(1, 1, 1), station_equal=False,
              report_datasets=False):
    training = optimizer is not None
    if station_equal and (training or task != "point"):
        raise ValueError("Station-equal metrics require non-training point evaluation.")
    if report_datasets and training:
        raise ValueError("Dataset metrics require non-training evaluation.")
    model.train(training)
    loss_function = point_loss if task == "point" else quantile_loss
    metrics = MetricState(task)
    dataset_metrics = {}
    station_metrics = {}
    total_loss = 0.0
    batches = 0
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            inputs, targets, sample_mask, padding = unpack_batch(batch, device, source_mask)
            predictions, _ = model(inputs, padding_mask=padding)
            future_padding = padding[:, -targets.shape[1]:]
            loss = loss_function(predictions, targets, sample_mask, future_padding)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            metrics.update(predictions, targets, sample_mask, future_padding)
            if report_datasets:
                dataset_names = batch[10]["dataset_name"]
                if len(dataset_names) != len(targets):
                    raise ValueError("Dataset metadata must contain one name per sample.")
                indices_by_dataset = {}
                for index, (name, included) in enumerate(zip(dataset_names, sample_mask.tolist(), strict=True)):
                    if included:
                        indices_by_dataset.setdefault(name, []).append(index)
                for name, indices in indices_by_dataset.items():
                    if name not in dataset_metrics:
                        dataset_metrics[name] = MetricState(task)
                    dataset_metrics[name].update(
                        predictions[indices], targets[indices], sample_mask[indices], future_padding[indices],
                    )
            if station_equal:
                metadata = batch[10]
                station_keys = list(zip(metadata["dataset_name"], metadata["station_id_raw"], strict=True))
                if len(station_keys) != len(targets):
                    raise ValueError("Station metadata must contain one key per sample.")
                indices_by_station = {}
                for index, key in enumerate(station_keys):
                    indices_by_station.setdefault(key, []).append(index)
                for key, indices in indices_by_station.items():
                    if key not in station_metrics:
                        station_metrics[key] = MetricState(task)
                    station_metrics[key].update(
                        predictions[indices], targets[indices], sample_mask[indices], future_padding[indices],
                    )
            total_loss += loss.item()
            batches += 1
    result = metrics.values()
    if report_datasets:
        result.update(
            overall=result.copy(),
            per_dataset={name: dataset_metrics[name].values() for name in sorted(dataset_metrics)},
        )
    if station_equal:
        station_values = [state.values() for state in station_metrics.values()]
        result.update(
            mae=sum(value["mae"] for value in station_values) / len(station_values),
            mse=sum(value["mse"] for value in station_values) / len(station_values),
            stations=len(station_values),
        )
    result.update(loss=total_loss / batches, seconds=time.perf_counter() - started)
    return result


class EarlyStopping:
    def __init__(self, patience=3):
        if patience < 1:
            raise ValueError("Patience must be positive.")
        self.patience = patience
        self.best = math.inf
        self.counter = 0

    def update(self, value):
        if not math.isfinite(value):
            raise ValueError("Non-finite validation metric.")
        if value > self.best:
            self.counter += 1
        else:
            self.best = value
            self.counter = 0
        return self.counter >= self.patience


def fit(model, train_loader, val_loader, output_dir, device="cpu", task="point",
        epochs=50, learning_rate=1e-4, patience=3, source_mask=(1, 1, 1)):
    if epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid training hyperparameters.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters.")
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-7)
    stopping = EarlyStopping(patience)
    best = math.inf
    best_epoch = None
    checkpoint = output_dir / "best.pt"
    score_name = "mse" if task == "point" else "crps"
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, device, task, optimizer, source_mask)
        validation = run_epoch(model, val_loader, device, task, None, source_mask)
        score = validation[score_name]
        stop = stopping.update(score)
        scheduler.step()
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
        record = {"epoch": epoch, "train": train, "validation": validation}
        print(json.dumps(record, allow_nan=False), flush=True)
        with (output_dir / "history.jsonl").open("a", encoding="ascii") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        if stop:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    return {"best_epoch": best_epoch, "validation_metric": score_name, "best_validation": best}
