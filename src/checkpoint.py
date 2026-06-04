"""
Checkpoint utilities for Kaggle kernels.
Saves intermediate results so work survives time-limit kills.
"""
import json
import os
import time


_CHECKPOINT_DIR = "/kaggle/working/checkpoints"
_START_TIME = time.time()


def init():
    """Create checkpoint directory."""
    os.makedirs(_CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("/kaggle/working/output", exist_ok=True)


def save(name, data, fmt="parquet"):
    """Save a checkpoint: parquet for dataframes, json for dicts/lists."""
    path = os.path.join(_CHECKPOINT_DIR, name)
    if fmt == "parquet":
        data.write_parquet(path if path.endswith(".parquet") else path + ".parquet")
    elif fmt == "json":
        with open(path if path.endswith(".json") else path + ".json", "w") as f:
            json.dump(data, f, indent=2)
    print(f"[checkpoint] saved {name} ({elapsed():.0f}s elapsed)")


def load(name, fmt="parquet"):
    """Load a checkpoint if it exists, else return None."""
    import polars as pl
    path = os.path.join(_CHECKPOINT_DIR, name)
    if fmt == "parquet":
        fp = path if path.endswith(".parquet") else path + ".parquet"
        if os.path.exists(fp):
            print(f"[checkpoint] resuming from {name}")
            return pl.read_parquet(fp)
    elif fmt == "json":
        fp = path if path.endswith(".json") else path + ".json"
        if os.path.exists(fp):
            with open(fp) as f:
                print(f"[checkpoint] resuming from {name}")
                return json.load(f)
    return None


def exists(name):
    """Check if a checkpoint exists."""
    path = os.path.join(_CHECKPOINT_DIR, name)
    return (os.path.exists(path) or
            os.path.exists(path + ".parquet") or
            os.path.exists(path + ".json"))


def elapsed():
    """Seconds since kernel start."""
    return time.time() - _START_TIME


def time_ok(max_seconds=39600):
    """True if we're within the time budget (default 11h of 12h limit)."""
    return elapsed() < max_seconds


def save_metrics(metrics_dict, path="/kaggle/working/metrics.json"):
    """Save metrics.json to working dir for easy pull."""
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"[metrics] saved to {path}")
