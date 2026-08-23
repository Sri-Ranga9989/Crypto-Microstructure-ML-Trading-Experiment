"""CLI Runner for Experiment 3: Horizon & Feature Analysis."""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.experiments.experiment_3 import Experiment3Engine


def main():
    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    engine = Experiment3Engine(config=cfg, project_root=PROJECT_ROOT, random_seed=42)
    manifest = engine.run_full_grid()
    print("\n==================================================")
    print("EXPERIMENT 3 EXECUTION COMPLETE")
    print("==================================================")
    print(f"Total Configurations Evaluated: {manifest['total_configurations_evaluated']}")
    print(f"Best Configuration: {manifest['best_configuration']}")
    print("Report saved to: results/experiment_3_report.md")


if __name__ == "__main__":
    main()
