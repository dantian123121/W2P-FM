import json
import math
import re
import zipfile
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


CLIMATE_FEATURES = ("u100", "v100", "t2m", "d2m", "sp", "ssrd")
STATIC_FEATURES = ("capacity", "elevation_m", "terrain_tpi_1000m")
SCALES = ((24, 6), (72, 24), (72, 168))
MAX_HISTORY_LEN = 72
MAX_PRED_LEN = 168
SHARD_SIZE = 4096
MODES = ("train", "val", "test_time", "test_station")


def validate_train_fraction(value):
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("train_fraction must be finite and satisfy 0 < fraction <= 1.")
    return fraction


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise ValueError("Dataset and station identifiers must be ASCII letters, digits, '_' or '-'.")
    return value


def _dataset_names(values, label):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{label} must be a list of dataset names.")
    result = []
    for value in values:
        name = _identifier(value)
        if name in result:
            raise ValueError(f"Duplicate dataset in {label}: {name}")
        result.append(name)
    return tuple(result)


def load_normalization(path):
    state = json.loads(Path(path).read_text(encoding="ascii"))
    expected = {
        "schema_version": 1,
        "normalization": "standardization",
        "climate_features": list(CLIMATE_FEATURES),
        "station_static_feature_columns": list(STATIC_FEATURES),
    }
    for key, value in expected.items():
        if state[key] != value:
            raise ValueError(f"Normalization config mismatch: {key}")
    for column in CLIMATE_FEATURES:
        scaler = state["scalers"][column]
        if not np.isfinite(scaler["mean"]) or not np.isfinite(scaler["std"]) or scaler["std"] <= 0:
            raise ValueError(f"Invalid weather scaler: {column}")
    for column in STATIC_FEATURES[1:]:
        scaler = state["station_static_scalers"][column]
        if not np.isfinite(scaler["median"]) or not np.isfinite(scaler["iqr"]) or scaler["iqr"] <= 0:
            raise ValueError(f"Invalid static scaler: {column}")
    impute = state["station_static_impute_values"]
    for values in [impute["global"], *impute["by_station"].values()]:
        if not all(np.isfinite(values[column]) for column in STATIC_FEATURES) or values["capacity"] <= 0:
            raise ValueError("Invalid static imputation values.")
    return state


def _read_npz(path, fields):
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != set(fields):
            raise ValueError(f"Unexpected NPZ fields at {path}: {payload.files}")
        return {key: payload[key] for key in fields}


def _read_shard(path, count, history_len, pred_len, index_only=False):
    schema = {
        "history_power": ((count, history_len, 1), np.float32),
        "targets": ((count, pred_len), np.float32),
        "era5": ((count, history_len + pred_len, 6), np.float64),
        "gfs": ((count, pred_len, 6), np.float64),
        "ec": ((count, pred_len, 6), np.float64),
        "zktj": ((count, pred_len, 6), np.float64),
        "nwp_valid_mask": ((count, 3), np.float32),
        "start_hour": ((count,), np.int64),
        "alphaearth_index": ((count,), np.int16),
    }
    index_fields = {"history_power", "targets", "nwp_valid_mask", "start_hour", "alphaearth_index"}
    result = {}
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != len(schema) or set(members) != {name + ".npy" for name in schema}:
            raise ValueError(f"Unexpected sample shard fields: {path}")
        for name, (expected_shape, expected_dtype) in schema.items():
            member = name + ".npy"
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY version at {path}: {name}, {version}")
                if shape != expected_shape or dtype != np.dtype(expected_dtype):
                    raise ValueError(f"Invalid sample shape or dtype at {path}: {name}")
                if archive.getinfo(member).file_size != stream.tell() + math.prod(shape) * dtype.itemsize:
                    raise ValueError(f"Invalid sample array byte count at {path}: {name}")
                if not index_only or name in index_fields:
                    stream.seek(0)
                    result[name] = np.lib.format.read_array(stream, allow_pickle=False)
    return result


def _validate_shard_index(payload, path, count, start, version_count):
    for name in ("history_power", "targets"):
        if not np.isfinite(payload[name]).all():
            raise ValueError(f"Non-finite power values at {path}: {name}")
    if not np.array_equal(payload["start_hour"], np.arange(start, start + count, dtype=np.int64)):
        raise ValueError(f"Candidate hours are not the declared continuous split range: {path}")
    mask = payload["nwp_valid_mask"]
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f"NWP validity mask must be binary: {path}")
    versions = payload["alphaearth_index"]
    if np.any(versions < 0) or np.any(versions >= version_count):
        raise ValueError(f"Undeclared AlphaEarth version: {path}")


class DatasetStore:
    def __init__(self, data_root, normalization_path, data_regions, ZS_data_regions, train_fraction=1.0,
                 max_history_len=MAX_HISTORY_LEN, max_prediction_len=MAX_PRED_LEN):
        self.train_fraction = validate_train_fraction(train_fraction)
        if type(max_history_len) is not int or type(max_prediction_len) is not int or max_history_len <= 0 or max_prediction_len <= 0:
            raise ValueError("Maximum history/prediction lengths must be positive integers.")
        self.max_history_len = max_history_len
        self.max_prediction_len = max_prediction_len
        self.data_regions = _dataset_names(data_regions, "data_regions")
        self.ZS_data_regions = _dataset_names(ZS_data_regions, "ZS_data_regions")
        if set(self.data_regions) & set(self.ZS_data_regions):
            raise ValueError("data_regions and ZS_data_regions must be disjoint.")
        datasets = sorted(self.data_regions + self.ZS_data_regions)
        if not datasets:
            raise ValueError("At least one dataset must be selected.")
        self.data_root = Path(data_root)
        self.normalization = load_normalization(normalization_path)
        self.scalers = self.normalization["scalers"]
        self.station_static_scalers = self.normalization["station_static_scalers"]
        self.station_static_impute_values = self.normalization["station_static_impute_values"]
        self.station_static_features = {}
        self.station_image_features = {}
        self.station_alphaearth_features = {}
        self.station_metadata = {}
        self._manifests = {}
        self._shard_cache = OrderedDict()
        self._views = {}
        for dataset_id, dataset_name in enumerate(datasets, start=1):
            manifest = self._load_manifest(dataset_name)
            self._manifests[dataset_name] = manifest
            static_path = self.data_root / dataset_name / "static.npz"
            static = _read_npz(static_path, ("station_ids", "columns", "values"))
            if (static["station_ids"].shape != (len(manifest["station_ids"]),)
                    or static["station_ids"].dtype.kind != "U"
                    or static["station_ids"].tolist() != manifest["station_ids"]
                    or static["columns"].shape != (3,) or static["columns"].dtype.kind != "U"
                    or static["columns"].tolist() != list(STATIC_FEATURES)):
                raise ValueError(f"Invalid static station/column index: {static_path}")
            if static["values"].shape != (len(manifest["station_ids"]), 3) or static["values"].dtype.kind != "f":
                raise ValueError(f"Invalid static values shape or dtype: {static_path}")
            for row, station_id in enumerate(manifest["station_ids"]):
                key = (dataset_name, station_id)
                self.station_metadata[key] = {"dataset_id": dataset_id, "station_number": row + 1}
                self.station_static_features[key] = self._transform_static(key, static["values"][row])
                self._load_static_assets(key, manifest)

    def _load_manifest(self, dataset_name):
        root = (self.data_root / dataset_name).resolve()
        if not root.is_dir():
            raise ValueError(f"Unknown dataset: {dataset_name}")
        path = root / "manifest.json"
        manifest = json.loads(path.read_text(encoding="ascii"))
        if manifest["version"] != "sample_cache_v1" or manifest["dataset_name"] != dataset_name:
            raise ValueError(f"Invalid sample cache manifest: {path}")
        if manifest["climate_features"] != list(CLIMATE_FEATURES) or manifest["static_features"] != list(STATIC_FEATURES):
            raise ValueError(f"Invalid feature order: {path}")
        stations = manifest["station_ids"]
        if not isinstance(stations, list) or not stations:
            raise ValueError(f"Missing station IDs: {path}")
        for station in stations:
            _identifier(station)
        if len(set(stations)) != len(stations):
            raise ValueError(f"Duplicate station IDs: {path}")
        preds = manifest["preds"]
        if (not isinstance(preds, list) or not preds
                or any(type(pred) is not int or pred not in {6, 24, 168} for pred in preds)
                or len(set(preds)) != len(preds)):
            raise ValueError(f"Invalid prediction scales: {path}")
        if not isinstance(manifest["stations"], dict) or set(manifest["stations"]) != set(stations):
            raise ValueError(f"Station metadata does not match station IDs: {path}")
        paths = set()
        for station in stations:
            meta = manifest["stations"][station]
            if type(meta["series_length"]) is not int or meta["series_length"] <= 0:
                raise ValueError(f"Invalid series length: {path}, {station}")
            versions = meta["alphaearth_versions"]
            if (not isinstance(versions, list) or not versions
                    or any(type(version) is not int for version in versions)
                    or versions != list(range(len(versions)))):
                raise ValueError(f"AlphaEarth versions must be consecutive integers starting at zero: {path}, {station}")
            if not isinstance(meta["shards"], dict) or not meta["shards"]:
                raise ValueError(f"Missing shard declarations: {path}, {station}")
            for mode, scales in meta["shards"].items():
                if mode not in MODES or not isinstance(scales, dict) or set(scales) != {str(pred) for pred in preds}:
                    raise ValueError(f"Invalid mode or missing shard scale: {path}, {station}, {mode}")
                for pred, shards in scales.items():
                    if not isinstance(shards, list):
                        raise ValueError(f"Expected an ordered shard list: {path}, {station}, {mode}, {pred}")
                    for shard in shards:
                        if not isinstance(shard, dict) or set(shard) != {"path", "count"}:
                            raise ValueError(f"Invalid shard declaration: {path}, {station}")
                        if type(shard["count"]) is not int or not 0 < shard["count"] <= SHARD_SIZE:
                            raise ValueError(f"Invalid shard count: {path}, {station}")
                        if not isinstance(shard["path"], str) or not shard["path"]:
                            raise ValueError(f"Invalid shard path: {path}, {station}")
                        relative = Path(shard["path"])
                        resolved = (root / relative).resolve()
                        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".npz" or not resolved.is_relative_to(root):
                            raise ValueError(f"Shard path must stay within its dataset: {path}, {shard['path']}")
                        if resolved in paths:
                            raise ValueError(f"Duplicate shard path: {resolved}")
                        paths.add(resolved)
        return manifest

    def _normalize_weather(self, values):
        normalized = values.copy()
        for index, column in enumerate(CLIMATE_FEATURES):
            scaler = self.scalers[column]
            normalized[:, :, index] = (normalized[:, :, index] - scaler["mean"]) / (scaler["std"] + 1e-8)
        normalized = normalized.astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized weather.")
        return normalized

    def _transform_static(self, station_key, values):
        impute = self.station_static_impute_values
        dataset_impute = impute["by_station"]["::".join(station_key)]
        result = []
        for index, column in enumerate(STATIC_FEATURES):
            value = pd.Series([values[index]]).replace([np.inf, -np.inf], np.nan)
            value = value.fillna(dataset_impute[column]).astype(np.float32)
            if column == "capacity":
                if (value <= 0).any():
                    raise ValueError("Capacity must be positive.")
                transformed = np.log(value)
            else:
                scaler = self.station_static_scalers[column]
                transformed = (value - float(scaler["median"])) / float(scaler["iqr"])
            result.append(np.asarray(transformed, dtype=np.float32))
        features = np.stack(result, axis=1)[0]
        if not np.isfinite(features).all():
            raise ValueError("Non-finite static features.")
        return torch.from_numpy(features)

    def _load_static_assets(self, key, manifest):
        dataset_name, station_id = key
        root = self.data_root / dataset_name
        payload = torch.load(root / "satellite" / f"{station_id}.pt", map_location="cpu", weights_only=True)
        if set(payload) != {"class_ids"}:
            raise ValueError("Satellite payload must contain only class_ids.")
        labels = payload["class_ids"]
        if not torch.is_tensor(labels) or labels.shape != (9,) or labels.dtype != torch.int64:
            raise ValueError("Satellite class_ids must have shape [9] and dtype int64.")
        if ((labels < 0) | (labels >= 5)).any():
            raise ValueError("Satellite class_ids must be in [0, 4].")
        self.station_image_features[key] = labels
        for version in manifest["stations"][station_id]["alphaearth_versions"]:
            payload = torch.load(root / "alphaearth" / station_id / f"asset_{version:03d}.pt", map_location="cpu", weights_only=True)
            if set(payload) != {"features"}:
                raise ValueError("AlphaEarth payload must contain only features.")
            features = payload["features"]
            if not torch.is_tensor(features) or features.shape != (1, 64) or features.dtype != torch.float32:
                raise ValueError("AlphaEarth features must have shape [1,64] and dtype float32.")
            if not torch.isfinite(features).all():
                raise ValueError("AlphaEarth features must be finite.")
            self.station_alphaearth_features[(key, version)] = features

    def _load_shard(self, key, path, count, start, history_len, pred_len):
        if path not in self._shard_cache:
            if len(self._shard_cache) == 2:
                self._shard_cache.popitem(last=False)
            payload = _read_shard(path, count, history_len, pred_len)
            version_count = len(self._manifests[key[0]]["stations"][key[1]]["alphaearth_versions"])
            _validate_shard_index(payload, path, count, start, version_count)
            if not np.isfinite(payload["era5"]).all():
                raise ValueError(f"Non-finite ERA5 values: {path}")
            payload["era5"] = self._normalize_weather(payload["era5"])
            for index, source in enumerate(("gfs", "ec", "zktj")):
                values = payload[source]
                valid = payload["nwp_valid_mask"][:, index] == 1
                if not np.isfinite(values).all() or np.any(values[~valid] != 0):
                    raise ValueError(f"NWP values must be finite and invalid sources strictly zero: {path}, {source}")
                normalized = np.zeros(values.shape, dtype=np.float32)
                normalized[valid] = self._normalize_weather(values[valid])
                payload[source] = normalized
            self._shard_cache[path] = payload
        self._shard_cache.move_to_end(path)
        return self._shard_cache[path]

    def dataset(self, mode, history_len, pred_len):
        if mode not in MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        if type(history_len) is not int or type(pred_len) is not int or (history_len, pred_len) not in SCALES:
            raise ValueError(f"Unsupported hourly scale: {(history_len, pred_len)}")
        if history_len > self.max_history_len or pred_len > self.max_prediction_len:
            raise ValueError("Requested scale exceeds the configured maximum lengths.")
        key = (mode, history_len, pred_len)
        if key not in self._views:
            self._views[key] = WindPowerDataset(self, mode, history_len, pred_len)
        return self._views[key]


class WindPowerDataset(Dataset):
    """A lightweight mode/scale view. Each item is the fixed 14-tuple."""

    def __init__(self, store, mode, history_len, pred_len):
        self.store = store
        self.mode = mode
        self.history_len = history_len
        self.pred_len = pred_len
        self.max_history_len = store.max_history_len
        self.max_prediction_len = store.max_prediction_len
        self._sample_ends = [0]
        self.samples = self._create_samples_index()
        if not self.samples:
            raise ValueError(f"No valid samples: mode={mode}, H={history_len}, P={pred_len}, train_fraction={store.train_fraction}")

    def _create_samples_index(self):
        active = set(self.store.ZS_data_regions if self.mode == "test_station" else self.store.data_regions)
        if not active:
            raise ValueError(f"No datasets selected for mode {self.mode}.")
        samples = []
        for key in self.store.station_metadata:
            if key[0] not in active:
                continue
            manifest = self.store._manifests[key[0]]
            meta = manifest["stations"][key[1]]
            if self.pred_len not in manifest["preds"] or self.mode not in meta["shards"] or str(self.pred_len) not in meta["shards"][self.mode]:
                raise ValueError(f"Missing station mode/scale: {key}, {self.mode}, {self.pred_len}")
            series_length = meta["series_length"]
            original_train_end = int(series_length * 0.7)
            val_end = int(series_length * (0.7 + 0.1))
            if self.mode == "train":
                begin, end = 0, original_train_end
            elif self.mode == "val":
                begin, end = original_train_end, val_end
            else:
                begin, end = val_end, series_length
            candidates = max(0, end - begin - self.history_len - self.pred_len)
            shards = meta["shards"][self.mode][str(self.pred_len)]
            if len(shards) != (candidates + SHARD_SIZE - 1) // SHARD_SIZE:
                raise ValueError(f"Shard count does not cover the original split: {key}, {self.mode}, {self.pred_len}")
            station_begin = self._sample_ends[-1]
            for part, shard in enumerate(shards):
                offset = part * SHARD_SIZE
                count = min(SHARD_SIZE, candidates - offset)
                if shard["count"] != count:
                    raise ValueError(f"Shard must contain 4096 candidates or the final remainder: {key}, {shard['path']}")
                path = (self.store.data_root / key[0] / shard["path"]).resolve()
                start = begin + offset
                payload = _read_shard(path, count, self.history_len, self.pred_len, index_only=True)
                _validate_shard_index(payload, path, count, start, len(meta["alphaearth_versions"]))
                valid = (
                    (np.count_nonzero(payload["history_power"][:, :, 0] == 0, axis=1) <= self.history_len / 3)
                    & (np.count_nonzero(payload["targets"] == 0, axis=1) <= self.pred_len / 3)
                )
                if self.mode == "train":
                    reduced = int(original_train_end * self.store.train_fraction)
                    valid &= payload["start_hour"] + self.history_len + self.pred_len < reduced
                rows = np.flatnonzero(valid)
                if rows.size:
                    samples.append((key, path, count, start, rows))
                    self._sample_ends.append(self._sample_ends[-1] + len(rows))
            if self._sample_ends[-1] == station_begin:
                raise ValueError(f"No valid samples for station: {key}, {self.mode}, H={self.history_len}, P={self.pred_len}")
        return samples

    def __len__(self):
        return self._sample_ends[-1]

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        shard_index = bisect_right(self._sample_ends, idx) - 1
        key, path, count, start, rows = self.samples[shard_index]
        row = int(rows[idx - self._sample_ends[shard_index]])
        payload = self.store._load_shard(key, path, count, start, self.history_len, self.pred_len)
        hist_power = payload["history_power"][row]
        target = payload["targets"][row]
        era5 = payload["era5"][row]
        hist_climate, future_era5 = era5[:self.history_len], era5[self.history_len:]
        future_weather = [payload[source][row] for source in ("gfs", "ec", "zktj")]
        nwp_valid_mask = payload["nwp_valid_mask"][row].copy()
        hist_power = np.pad(hist_power, ((self.max_history_len - self.history_len, 0), (0, 0)))
        hist_climate = np.pad(hist_climate, ((self.max_history_len - self.history_len, 0), (0, 0)))
        future_era5 = np.pad(future_era5, ((0, self.max_prediction_len - self.pred_len), (0, 0)))
        era5_all = np.concatenate([hist_climate, future_era5], axis=0)
        future_weather = [np.pad(values, ((0, self.max_prediction_len - self.pred_len), (0, 0))) for values in future_weather]
        target = np.pad(target, (0, self.max_prediction_len - self.pred_len))
        padding_mask = np.zeros(self.max_history_len + self.max_prediction_len, dtype=np.float32)
        padding_mask[self.max_history_len - self.history_len:self.max_history_len + self.pred_len] = 1.0
        dataset_id = self.store.station_metadata[key]["dataset_id"]
        start_hour = int(payload["start_hour"][row])
        alphaearth_index = int(payload["alphaearth_index"][row])
        meta = {
            "dataset_number": dataset_id, "dataset_name": key[0], "dataset_id_raw": dataset_id,
            "station_number": self.store.station_metadata[key]["station_number"],
            "station_name": key[1], "station_id_raw": key[1],
            "hist_start_hour": start_hour, "forecast_start_hour": start_hour + self.history_len,
            "history_len": self.history_len, "prediction_len": self.pred_len,
            "weather_mask_order": "GFS,EC,zhongketianji",
            "alphaearth_index": alphaearth_index, "alphaearth_window_size_m": 100,
        }
        return (
            torch.from_numpy(hist_power), torch.from_numpy(target), torch.from_numpy(era5_all),
            *(torch.from_numpy(values) for values in future_weather),
            torch.from_numpy(nwp_valid_mask), 1, torch.from_numpy(padding_mask), dataset_id, meta,
            self.store.station_static_features[key], self.store.station_image_features[key],
            self.store.station_alphaearth_features[(key, alphaearth_index)],
        )
