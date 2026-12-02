"""
run_pipeline.py - one command that reproduces the notebook end to end.
"""

import argparse

import matplotlib
matplotlib.use("Agg")

from har.config import Config
from har.environment import capture_environment
from har.data import prepare_data
from har import eda, preprocessing, models, training, evaluation


STAGES = ["env", "eda", "train", "eval"]


def main(stages):
    Config.ensure_dirs()

    if "env" in stages:
        capture_environment(Config.ENV_PATH)

    data, train, val, test = prepare_data()

    if "eda" in stages:
        eda.run_eda(train, val, test, Config.FIGURES_DIR)

    pre = preprocessing.preprocess_all(train, val, test)

    if "train" in stages:
        training.train_model(models.build_mlp_model, pre["X_train"], train["y"], pre["X_val"], val["y"], "MLP_Model")
        training.train_model(models.build_cnn_model, pre["signals_train"], train["y"], pre["signals_val"], val["y"], "CNN_1D_Model")

    if "eval" in stages:
        evaluation.run_evaluation(test["subjects"])


def parse_args():
    parser = argparse.ArgumentParser(description="Run the HAR pipeline end to end.")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=STAGES,
        help="Which stages to run (default: all).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.stages)
