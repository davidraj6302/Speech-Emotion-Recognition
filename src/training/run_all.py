"""Master workflow script: validate dataset, train all models in dependency order, evaluate, and plot.

Usage:
    python -m src.training.run_all
    python -m src.training.run_all --skip-existing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import List, Tuple

from config.settings import ensure_project_dirs


def _run_step(name: str, module: str, extra_args: List[str]) -> None:
    print(f"\n{'=' * 60}\nSTEP: {name} ({module})\n{'=' * 60}")
    cmd = [sys.executable, "-m", module, *extra_args]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step '{name}' failed with exit code {res.returncode}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full SER training and evaluation pipeline.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training steps whose valid model artifacts already exist.",
    )
    args = parser.parse_args()

    ensure_project_dirs()
    skip_flag = ["--skip-existing"] if args.skip_existing else []

    steps: List[Tuple[str, str, List[str]]] = [
        ("1. Dataset Validation", "src.training.validate_dataset", []),
        ("2. Classical ML (Static-13 & 39-dim MFCC)", "src.training.train_classical", skip_flag),
        ("3. Neutral-Only Speech Baseline", "src.training.train_neutral", []),
        ("4. Gaussian HMM Sequence Model", "src.training.train_hmm", skip_flag),
        ("5. PyTorch DNN", "src.training.train_dnn", skip_flag),
        ("6. PyTorch HNN", "src.training.train_hnn", skip_flag),
        ("7. PyTorch DNN-HNN Hybrid & HMM Integration", "src.training.train_hybrid", skip_flag),
        ("8. Unified Evaluation & Visualizations", "src.evaluation.run_evaluation", []),
    ]

    for name, mod, step_args in steps:
        _run_step(name, mod, step_args)

    print("\nAll training, evaluation, and visualization steps completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
