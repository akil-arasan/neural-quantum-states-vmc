"""Run model comparison: RBM vs MLP on TFIM."""

import argparse
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Model architecture comparison")
    parser.add_argument("--config", type=str, default="configs/tfim_1d_rbm.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Model comparison script loaded. Config: {args.config}")
    print("Full implementation pending.")


if __name__ == "__main__":
    main()
