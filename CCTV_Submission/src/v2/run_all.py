from __future__ import annotations

import argparse
import json

import torch

from src.v2 import extract as v2extract
from src.v2 import report as v2report
from src.v2.experiments import ensure_specs
from src.v2.paths import FEATURES_DIR, RESULTS_DIR
from src.v2.train import run_experiment

ORDER = ["B0", "E1a", "E1b", "E1c", "E2_videomae", "E2_videomae_center", "E2_clip", "E2_clip_center", "E3_person", "E3_person_center"]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--max-folds", type=int, default=0)
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    specs = ensure_specs()
    if not args.skip_extract:
        needed = []
        for exp in ORDER:
            feature = specs[exp]["feature"]
            if not feature.endswith(".npz"):
                feature += ".npz"
            if not (FEATURES_DIR / feature).exists():
                needed.append(exp)
        if any(exp.startswith("E2_videomae") for exp in needed):
            v2extract.extract_videomae(device)
        if any(exp.startswith("E2_clip") for exp in needed):
            v2extract.extract_clip(device, person=False)
        if any(exp.startswith("E3_person") for exp in needed):
            v2extract.extract_clip(device, person=True)
    for exp in ORDER:
        if (RESULTS_DIR / f"metrics_{exp}.json").exists():
            print(f"SKIP {exp}: summary exists", flush=True)
            continue
        print(f"RUN {exp}", flush=True)
        run_experiment(exp, device, args.max_folds, False)
    if not args.skip_report:
        path = v2report.make_report()
        print(f"REPORT={path}", flush=True)


if __name__ == "__main__":
    main()
