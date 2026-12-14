from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = PROJECT_ROOT / "experiments" / "v2"
RESULTS_DIR = V2_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
REPORTS_DIR = V2_ROOT / "reports"
FEATURES_DIR = V2_ROOT / "features"
FOLDS_CSV = RESULTS_DIR / "folds.csv"
COMPARISON_CSV = RESULTS_DIR / "comparison.csv"
BEST_JSON = RESULTS_DIR / "best_pipeline.json"
BASELINE_FEATURES = PROJECT_ROOT / "results" / "features" / "resnet50_32f_c77883d3ab85d0b2.npz"

SEED = 42
N_SPLITS = 5
N_REPEATS = 3
INNER_FOLDS = 3
EPOCHS = 20
INNER_EPOCHS = 20
PATIENCE = 6
BATCH_SIZE = 32
HIDDEN_DIM = 256
NUM_LAYERS = 1
DROPOUT = 0.3
LR = 0.001
WEIGHT_DECAY = 0.0001
LABEL_SMOOTHING = 0.05
NOISE_STD = 0.02
FRAME_DROPOUT = 0.1
TEMPORAL_SHIFT = 1
MIXUP = 0.1

for _directory in (V2_ROOT, RESULTS_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, FEATURES_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
