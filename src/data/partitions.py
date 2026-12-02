from __future__ import annotations

import numpy as np
import pandas as pd


def dirichlet_partition(
    frame: pd.DataFrame,
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
    minimum_samples_per_client: int = 1,
) -> pd.DataFrame:
    """Partition rows by class using a reproducible Dirichlet allocation.

    The returned frame contains all input rows exactly once plus a `client_id` column.
    This is a simulation of hospital ownership, not evidence about real hospitals.
    """
    if frame.empty:
        raise ValueError("Cannot partition an empty dataframe")
    if num_clients < 2 or alpha <= 0:
        raise ValueError("num_clients must be >= 2 and alpha must be positive")
    if minimum_samples_per_client < 0:
        raise ValueError("minimum_samples_per_client cannot be negative")
    if len(frame) < num_clients * minimum_samples_per_client:
        raise ValueError("Not enough rows to satisfy minimum_samples_per_client")

    rng = np.random.default_rng(seed)
    assignments = np.full(len(frame), -1, dtype=int)
    row_positions = np.arange(len(frame))
    labels = frame["dx"].astype(str).to_numpy()

    for label in sorted(set(labels)):
        positions = row_positions[labels == label]
        rng.shuffle(positions)
        proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=float))
        counts = rng.multinomial(len(positions), proportions)
        start = 0
        for client_id, count in enumerate(counts):
            assignments[positions[start : start + count]] = client_id
            start += count

    # Repair empty clients by moving samples from the largest client. This keeps
    # the partition usable while making the repair explicit and deterministic.
    counts = np.bincount(assignments, minlength=num_clients)
    for client_id in np.where(counts < minimum_samples_per_client)[0]:
        needed = minimum_samples_per_client - counts[client_id]
        for _ in range(needed):
            donor = int(np.argmax(counts))
            if counts[donor] <= minimum_samples_per_client:
                raise RuntimeError("Unable to satisfy client minimum-size constraint")
            candidates = np.where(assignments == donor)[0]
            move_position = int(candidates[0])
            assignments[move_position] = client_id
            counts[donor] -= 1
            counts[client_id] += 1

    if np.any(assignments < 0) or len(np.unique(np.arange(len(frame)))) != len(frame):
        raise AssertionError("Partition assignment is incomplete")
    result = frame.copy().reset_index(drop=True)
    result["client_id"] = [f"hospital_{i + 1}" for i in assignments]
    return result


def client_class_counts(partitioned: pd.DataFrame) -> pd.DataFrame:
    required = {"client_id", "dx"}
    missing = required - set(partitioned.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return pd.crosstab(partitioned["client_id"], partitioned["dx"]).sort_index()
