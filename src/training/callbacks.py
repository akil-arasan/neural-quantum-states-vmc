"""Training callbacks for logging and early stopping."""

from pathlib import Path
import json


class EnergyLogger:
    """Logs energy and variance during VMC optimization."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history = []

    def __call__(self, step: int, log_data: dict, driver):
        entry = {"step": step, "energy": log_data["Energy"].mean.real, "variance": log_data["Energy"].variance.real}
        self.history.append(entry)

    def save(self):
        with open(self.output_dir / "training_log.json", "w") as f:
            json.dump(self.history, f, indent=2)
