"""Shared utilities: seeding, timing, memory, CodeCarbon, JSON I/O."""
from __future__ import annotations

import json
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
import torch

from src.config import CODECARBON_DIR, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def environment_info() -> dict:
    import transformers
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
    }
    try:
        import peft
        info["peft"] = peft.__version__
    except ImportError:
        pass
    return info


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


class PeakRSS:
    """Samples the resident set size of this process in a background thread."""

    def __init__(self, interval: float = 0.2):
        import threading
        self.interval = interval
        self.peak = rss_gb()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_gb())
            time.sleep(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, rss_gb())


@contextmanager
def carbon_tracker(project_name: str):
    """CodeCarbon tracker in offline mode (Ethiopia grid), writing to logs/codecarbon/."""
    from codecarbon import OfflineEmissionsTracker
    CODECARBON_DIR.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(
        project_name=project_name,
        country_iso_code="ETH",
        output_dir=str(CODECARBON_DIR),
        output_file="emissions.csv",
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    result = {}
    try:
        yield result
    finally:
        emissions = tracker.stop()
        data = tracker.final_emissions_data
        result.update({
            "project_name": project_name,
            "emissions_kg_co2eq": float(emissions or 0.0),
            "energy_kwh": float(getattr(data, "energy_consumed", 0.0) or 0.0),
            "duration_s": float(getattr(data, "duration", 0.0) or 0.0),
            "cpu_power_w": float(getattr(data, "cpu_power", 0.0) or 0.0),
            "country_iso_code": "ETH",
        })


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}

