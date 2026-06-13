"""Optimizer configurations for VMC training."""


def get_optimizer(name: str, **kwargs):
    """Factory for optimizer selection."""
    import netket as nk

    optimizers = {
        "sgd": nk.optimizer.Sgd,
        "adam": nk.optimizer.Adam,
    }
    if name not in optimizers:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(optimizers.keys())}")
    return optimizers[name](**kwargs)
