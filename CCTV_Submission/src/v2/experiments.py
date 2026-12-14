from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.v2.paths import RESULTS_DIR

SPECS_DIR = RESULTS_DIR / "specs"


def default_specs() -> dict[str, dict]:
    return {
        "B0": {
            "feature": "resnet50_32f_c77883d3ab85d0b2.npz",
            "transform": "raw",
            "weighting": "balanced",
            "notes": "baseline ResNet50-32f GRU with v1 augmentation, re-run under v2 folds",
        },
        "E1a": {
            "feature": "resnet50_32f_c77883d3ab85d0b2.npz",
            "transform": "center",
            "weighting": "balanced",
            "notes": "per-video temporal mean subtraction only",
        },
        "E1b": {
            "feature": "resnet50_32f_c77883d3ab85d0b2.npz",
            "transform": "diff",
            "weighting": "balanced",
            "notes": "adjacent temporal differences only",
        },
        "E1c": {
            "feature": "resnet50_32f_c77883d3ab85d0b2.npz",
            "transform": "center_diff",
            "weighting": "balanced",
            "notes": "concatenation of centered features and temporal differences",
        },
        "E2_videomae": {
            "feature": "videomae_k4_v2.npz",
            "transform": "raw",
            "weighting": "balanced",
            "notes": "VideoMAE Kinetics clip features with GRU head",
        },
        "E2_videomae_center": {
            "feature": "videomae_k4_v2.npz",
            "transform": "center",
            "weighting": "balanced",
            "notes": "VideoMAE clip features with per-video mean subtraction",
        },
        "E2_clip": {
            "feature": "clip16_v2.npz",
            "transform": "raw",
            "weighting": "balanced",
            "notes": "CLIP ViT-B/16 frame features with GRU head",
        },
        "E2_clip_center": {
            "feature": "clip16_v2.npz",
            "transform": "center",
            "weighting": "balanced",
            "notes": "CLIP frame features with per-video mean subtraction",
        },
        "E3_person": {
            "feature": "person_clip16_v2.npz",
            "transform": "raw",
            "weighting": "balanced",
            "notes": "YOLO person-crop CLIP frame features",
        },
        "E3_person_center": {
            "feature": "person_clip16_v2.npz",
            "transform": "center",
            "weighting": "balanced",
            "notes": "YOLO person-crop CLIP features, centered",
        },
    }


def ensure_specs() -> dict[str, dict]:
    SPECS_DIR.mkdir(parents=True, exist_ok=True)
    specs = default_specs()
    path = SPECS_DIR / "specs.json"
    if path.exists():
        specs.update(json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return specs


def get_spec(exp: str) -> dict:
    specs = ensure_specs()
    if exp not in specs:
        raise KeyError(f"Unknown experiment {exp}; known: {sorted(specs)}")
    return specs[exp]


def save_spec(exp: str, spec: dict) -> Path:
    specs = ensure_specs()
    specs[exp] = spec
    path = SPECS_DIR / "specs.json"
    path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return path


def add_group_robust_specs(base_exp: str) -> list[str]:
    specs = ensure_specs()
    if base_exp not in specs:
        raise KeyError(f"Unknown base experiment {base_exp}")
    base = dict(specs[base_exp])
    names = []
    for suffix, weighting in (("gb", "group_balanced"), ("gd", "groupdro")):
        name = f"E4_{base_exp}_{suffix}"
        spec = dict(base)
        spec["weighting"] = weighting
        spec["base_experiment"] = base_exp
        spec["notes"] = f"group-robust variant of {base_exp} with {weighting}"
        save_spec(name, spec)
        names.append(name)
    return names


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--add-e4-from", help="create group-balanced and group-DRO specs from this completed E1-E3 experiment")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.add_e4_from:
        names = add_group_robust_specs(args.add_e4_from)
        print(f"ADDED={','.join(names)}", flush=True)
    if args.list or not args.add_e4_from:
        for name in sorted(ensure_specs()):
            print(name, flush=True)


if __name__ == "__main__":
    main()
