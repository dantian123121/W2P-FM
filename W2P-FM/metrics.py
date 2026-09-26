import numpy as np
import torch


QUANTILES = tuple(i / 100.0 for i in range(5, 100, 5))
MEDIAN_INDEX = 9


def _validate_targets(targets, sample_mask, padding_mask):
    if targets.ndim != 2 or padding_mask.shape != targets.shape:
        raise ValueError("Targets and padding must have shape [B, P].")
    if sample_mask.shape != targets.shape[:1]:
        raise ValueError("Sample mask must have shape [B].")
    if not torch.all((sample_mask == 0) | (sample_mask == 1)):
        raise ValueError("Sample mask must be binary.")
    if not torch.all((padding_mask == 0) | (padding_mask == 1)):
        raise ValueError("Padding mask must be binary.")
    counts = padding_mask.sum(dim=1)
    if not torch.any(sample_mask != 0) or torch.any(counts[sample_mask != 0] <= 0):
        raise ValueError("No valid target points in an included sample.")
    if not torch.isfinite(targets).all():
        raise ValueError("Non-finite targets.")


def point_loss(predictions, targets, sample_mask, padding_mask):
    _validate_targets(targets, sample_mask, padding_mask)
    if predictions.shape != targets.shape or not torch.isfinite(predictions).all():
        raise ValueError("Point predictions must be finite with shape [B, P].")
    sample_mask = sample_mask.to(predictions.dtype)
    errors = (predictions - targets) ** 2
    point_mask = sample_mask.unsqueeze(1) * padding_mask.to(predictions.dtype)
    per_sample = (errors * point_mask).sum(dim=1) / (point_mask.sum(dim=1) + 1e-8)
    return (per_sample * sample_mask).sum() / (sample_mask.sum() + 1e-8)


def quantile_loss(predictions, targets, sample_mask, padding_mask):
    _validate_targets(targets, sample_mask, padding_mask)
    if predictions.shape != (*targets.shape, len(QUANTILES)):
        raise ValueError("Quantile predictions must have shape [B, P, 19].")
    if not torch.isfinite(predictions).all():
        raise ValueError("Non-finite quantile predictions.")
    targets = targets.to(predictions.dtype)
    levels = predictions.new_tensor(QUANTILES).view(1, 1, -1)
    diff = targets.unsqueeze(-1) - predictions
    pinball = torch.maximum(levels * diff, (levels - 1.0) * diff).mean(dim=-1)
    point_mask = sample_mask.to(predictions.dtype).view(-1, 1) * padding_mask.to(predictions.dtype)
    counts = point_mask.sum(dim=1)
    per_sample = (pinball * point_mask).sum(dim=1) / counts.clamp_min(1e-8)
    return per_sample[counts > 0].mean()


class MetricState:
    def __init__(self, task="point"):
        if task not in {"point", "quantile"}:
            raise ValueError("Unknown prediction task.")
        self.task = task
        self.sample_count = 0
        self.point_count = 0
        self.sample_mse_sum = 0.0
        self.squared_sum = 0.0
        self.abs_sum = 0.0
        self.crps_sum = 0.0
        self.interval_score_sum = 0.0

    def update(self, predictions, targets, sample_mask, padding_mask):
        _validate_targets(targets, sample_mask, padding_mask)
        expected = targets.shape if self.task == "point" else (*targets.shape, len(QUANTILES))
        if predictions.shape != expected or not torch.isfinite(predictions).all():
            raise ValueError("Prediction shape or finite-value check failed.")
        selected = sample_mask.detach().cpu().numpy() != 0
        preds = predictions.detach().cpu().numpy().astype(np.float64)[selected]
        target = targets.detach().cpu().numpy().astype(np.float64)[selected]
        padding = padding_mask.detach().cpu().numpy().astype(np.float64)[selected]
        self.sample_count += len(target)
        self.point_count += int(padding.sum())
        if self.task == "point":
            errors = preds - target
            self.sample_mse_sum += float(np.sum(np.sum(errors ** 2 * padding, axis=1) / padding.sum(axis=1)))
            self.abs_sum += float(np.sum(np.abs(errors) * padding))
        else:
            mask = padding.astype(bool)
            valid_preds, valid_targets = preds[mask], target[mask]
            levels = np.asarray(QUANTILES, dtype=np.float64).reshape(1, -1)
            diff = valid_targets[:, None] - valid_preds
            pinball = np.maximum(levels * diff, (levels - 1.0) * diff)
            self.crps_sum += float(np.sum(2.0 * np.mean(pinball, axis=-1)))
            errors = valid_preds[:, MEDIAN_INDEX] - valid_targets
            self.abs_sum += float(np.sum(np.abs(errors)))
            self.squared_sum += float(np.sum(errors ** 2))
            alpha = 1.0 - 0.80
            lower, upper = valid_preds[:, 1], valid_preds[:, 17]
            score = upper - lower
            score += 2.0 / alpha * np.maximum(lower - valid_targets, 0.0)
            score += 2.0 / alpha * np.maximum(valid_targets - upper, 0.0)
            self.interval_score_sum += float(np.sum(score))

    def values(self):
        if self.sample_count == 0 or self.point_count == 0:
            raise ValueError("Cannot evaluate an empty sample set.")
        result = {
            "mae": self.abs_sum / self.point_count,
            "mse": self.sample_mse_sum / self.sample_count if self.task == "point" else self.squared_sum / self.point_count,
            "samples": self.sample_count,
            "target_points": self.point_count,
        }
        if self.task == "quantile":
            result.update(crps=self.crps_sum / self.point_count, interval_score=self.interval_score_sum / self.point_count)
        return result
