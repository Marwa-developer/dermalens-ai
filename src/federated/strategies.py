from __future__ import annotations


def build_strategy(name: str, num_clients: int):
    """Build the current Flower strategy, importing Flower only when requested."""
    try:
        from flwr.serverapp.strategy import FedAdam, FedAvg
    except ImportError as exc:
        raise RuntimeError("Install a compatible Flower release before running federated experiments") from exc
    common = {"fraction_train": 1.0, "fraction_evaluate": 1.0, "min_available_nodes": num_clients}
    name = name.lower()
    if name == "fedavg":
        return FedAvg(**common)
    if name == "fedadam":
        return FedAdam(**common)
    raise ValueError("strategy must be fedavg or fedadam")
