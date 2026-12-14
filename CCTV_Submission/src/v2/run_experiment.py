from __future__ import annotations

import argparse

import torch

from src.v2.train import run_experiment


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    result = run_experiment(args.exp, device, args.max_folds, args.overwrite)
    print(f"RESULT={result}", flush=True)


if __name__ == "__main__":
    main()
