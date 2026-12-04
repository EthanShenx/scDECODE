"""Versioned, data-only checkpoints for donor summaries and fitted comparisons."""

from dataclasses import fields
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import h5py
import numpy as np
import pandas as pd

from .analysis import StepwiseDecomposition
from .core import Decomposition, Metric, Parameters, ProjectionChanges, Schema
from .estimate import Fit
from .pipeline import DonorStateProfiles
from .summaries import DonorSummaries

# These are the only record constructors reachable from a checkpoint.
_RECORDS = {cls.__name__: cls for cls in (
    StepwiseDecomposition, Fit, Decomposition, Metric, Schema, Parameters, ProjectionChanges,
    DonorStateProfiles, DonorSummaries,
)}
_ROOT_TYPES = (DonorStateProfiles, StepwiseDecomposition)


def _write_payload(store, root):
    records, record_ids = [], {}
    arrays = store.create_group("arrays")

    def encode(value):
        if type(value).__name__ in _RECORDS and type(value) is _RECORDS[type(value).__name__]:
            key = id(value)
            if key not in record_ids:
                record_ids[key] = len(records)
                records.append(None)
                attributes = {field.name: encode(getattr(value, field.name)) for field in fields(value)}
                records[record_ids[key]] = [type(value).__name__, attributes]
            return {"record": record_ids[key]}
        if isinstance(value, np.ndarray):
            key = str(len(arrays))
            arrays.create_dataset(key, data=value, compression="gzip" if value.ndim else None)
            return {"array": key}
        if isinstance(value, pd.DataFrame):
            # Donor rows have a contiguous index; keep categorical levels and numeric precision.
            columns = []
            for label, series in value.items():
                if isinstance(series.dtype, pd.CategoricalDtype):
                    columns.append([label, "category", encode(series.cat.codes.to_numpy()),
                                    encode(series.cat.categories.tolist()), series.cat.ordered])
                else:
                    columns.append([label, str(series.dtype), encode(series.tolist())])
            return {"donor_table": columns}
        if isinstance(value, dict):
            return {"mapping": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, tuple):
            return {"tuple": [encode(v) for v in value]}
        if isinstance(value, list):
            return [encode(v) for v in value]
        if isinstance(value, np.generic):
            return encode(value.item())
        if value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, pd.Timedelta):
            return {"timedelta_ns": value.value}
        if isinstance(value, pd.Timestamp):
            return {"timestamp": value.isoformat()}
        if isinstance(value, float) and not np.isfinite(value):
            return {"float": str(value)}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported checkpoint value of type {type(value).__name__}")

    encoded_root = encode(root)
    # A dataset avoids HDF5 attribute size limits for large gene sets and donor tables.
    store.create_dataset("manifest", data=json.dumps([encoded_root, records], allow_nan=False).encode())


def save_checkpoint(result, path):
    """Atomically save donor summaries or a stepwise decomposition to an HDF5 file."""
    if not isinstance(result, _ROOT_TYPES):
        raise TypeError("Save donor state profiles or a stepwise decomposition.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".scdecode-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with h5py.File(temporary, "w") as store:
            store.attrs["format"] = "scdecode-checkpoint"
            store.attrs["version"] = 1
            _write_payload(store, result)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_checkpoint(path):
    """Restore a donor or fitted checkpoint, including its schema, metric and design."""
    with h5py.File(path, "r") as store:
        if store.attrs.get("format") != "scdecode-checkpoint" or store.attrs.get("version") != 1:
            raise ValueError("Unrecognized scDECODE checkpoint format or version.")
        root, records = json.loads(store["manifest"][()])
        restored = {}

        def decode(value):
            if isinstance(value, list):
                return [decode(v) for v in value]
            if not isinstance(value, dict):
                return value
            tag, data = next(iter(value.items()))
            if tag == "record":
                if data not in restored:
                    name, attributes = records[data]
                    if name not in _RECORDS:
                        raise ValueError(f"Unknown checkpoint record {name!r}.")
                    result = _RECORDS[name](**{k: decode(v) for k, v in attributes.items()})
                    if isinstance(result, Metric):
                        result.weights.setflags(write=False)
                    restored[data] = result
                return restored[data]
            if tag == "array":
                return store["arrays"][data][()]
            if tag == "mapping":
                return {decode(k): decode(v) for k, v in data}
            if tag == "tuple":
                return tuple(decode(v) for v in data)
            if tag == "timedelta_ns":
                return pd.Timedelta(data, unit="ns")
            if tag == "timestamp":
                return pd.Timestamp(data)
            if tag == "float":
                return float(data)
            if tag == "donor_table":
                columns = {}
                for label, dtype, values, *category in data:
                    if dtype == "category":
                        series = pd.Categorical.from_codes(decode(values), categories=decode(category[0]),
                                                           ordered=category[1])
                    else:
                        series = pd.Series(decode(values), dtype=dtype)
                    columns[label] = series
                return pd.DataFrame(columns)
            raise ValueError(f"Unknown checkpoint value {tag!r}.")

        result = decode(root)
        if not isinstance(result, _ROOT_TYPES):
            raise ValueError("Invalid scDECODE checkpoint root.")
        return result
