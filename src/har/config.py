"""
config.py - configuration settings for the HAR project
"""

from pathlib import Path


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]   # repo root, works anywhere

    DATA_RAW      = PROJECT_ROOT / "data" / "raw"
    DATA_ZIPS     = PROJECT_ROOT / "data" / "zips"
    DATA_INTERIM  = PROJECT_ROOT / "data" / "interim"
    ARTIFACTS     = PROJECT_ROOT / "artifacts"
    FIGURES_DIR   = ARTIFACTS / "figures"
    RESULTS_DIR   = ARTIFACTS / "results"

    RAW_CACHE_PATH          = DATA_INTERIM / "uci_har.npz"
    PREPROCESSED_CACHE_PATH = DATA_INTERIM / "preprocessed_datasets.npz"
    SPLITS_PATH             = RESULTS_DIR / "splits.json"
    ENV_PATH                = RESULTS_DIR / "environment.json"
    EXPERIMENTS_CSV         = RESULTS_DIR / "experiments.csv"
    COMPARISON_CSV          = RESULTS_DIR / "comparison.csv"

    EPOCHS = 150
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-3
    SEED = 42

    @staticmethod
    def ensure_dirs() -> None:
        """Create the data/artifacts directories above if they don't already exist."""
        for path in (
            Config.DATA_RAW,
            Config.DATA_ZIPS,
            Config.DATA_INTERIM,
            Config.ARTIFACTS,
            Config.FIGURES_DIR,
            Config.RESULTS_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)
