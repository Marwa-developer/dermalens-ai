from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.dataset import load_manifest
from src.data.partitions import client_class_counts, dirichlet_partition


def prepare_client_manifests(train_manifest: str | Path, output_dir: str | Path, num_clients: int = 5, alpha: float = 0.5, seed: int = 42):
    frame = load_manifest(train_manifest)
    partitioned = dirichlet_partition(frame, num_clients=num_clients, alpha=alpha, seed=seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for client_id, client_frame in partitioned.groupby("client_id", sort=True):
        client_frame.to_csv(output / f"{client_id}.csv", index=False)
    partitioned.to_csv(output / "client_assignments.csv", index=False)
    client_class_counts(partitioned).to_csv(output / "client_class_counts.csv")
    return partitioned
