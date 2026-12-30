import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_experiment import dirichlet_partition


def test_partition_covers_each_sample_once() -> None:
    y = np.array([0] * 50 + [1] * 50)
    partitions = dirichlet_partition(y, clients=5, alpha=0.5, seed=42)
    combined = np.concatenate(partitions)
    assert len(partitions) == 5
    assert sorted(combined.tolist()) == list(range(100))
