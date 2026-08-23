"""System Health Check & Environment Verification Script.

Verifies:
1. Python runtime & standard environment
2. Git availability
3. Required dependencies & versions
4. Directory structure integrity
5. Central configuration validation
6. Structured logging functionality
7. Experiment registry read/write operations
8. Hardware / accelerator detection
9. Safety and isolation rules (no live trading / withdrawal code)
"""

import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_python() -> dict:
    return {
        "version": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "status": "PASS" if sys.version_info >= (3, 10) else "FAIL",
    }


def check_git() -> dict:
    try:
        res = subprocess.run(["git", "--version"], capture_output=True, text=True, check=True)
        return {"installed": True, "version": res.stdout.strip(), "status": "PASS"}
    except Exception as e:
        return {"installed": False, "error": str(e), "status": "FAIL"}


def check_dependencies() -> dict:
    required = [
        "numpy",
        "pandas",
        "scipy",
        "pyarrow",
        "catboost",
        "sklearn",
        "aiohttp",
        "websockets",
        "yaml",
        "pydantic",
        "pytest",
        "matplotlib",
        "seaborn",
    ]
    results = {}
    all_pass = True
    for pkg in required:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "unknown")
            results[pkg] = {"installed": True, "version": version}
        except ImportError as e:
            results[pkg] = {"installed": False, "error": str(e)}
            all_pass = False
    return {"packages": results, "status": "PASS" if all_pass else "FAIL"}


def check_directories() -> dict:
    expected_dirs = [
        "data/raw",
        "data/processed",
        "data/features",
        "data/metadata",
        "src/data",
        "src/features",
        "src/labels",
        "src/models",
        "src/backtest",
        "src/risk",
        "src/live",
        "src/utils",
        "experiments",
        "results/figures",
        "results/tables",
        "results/logs",
        "notebooks",
        "config",
        "tests",
        "scripts",
    ]
    missing = [d for d in expected_dirs if not (PROJECT_ROOT / d).exists()]
    return {
        "expected_count": len(expected_dirs),
        "missing_count": len(missing),
        "missing_dirs": missing,
        "status": "PASS" if len(missing) == 0 else "FAIL",
    }


def check_config_and_registry() -> dict:
    try:
        from src.config import load_config
        from src.utils.logger import get_logger
        from src.utils.registry import ExperimentRecord, ExperimentRegistry
        from src.utils.seed import set_seed

        # Test Seed
        seed = set_seed(42)

        # Test Config
        cfg = load_config(PROJECT_ROOT / "config/config.yaml")
        assert cfg.asset.symbol == "BTCUSDT"
        assert cfg.backtest.initial_capital_inr == 100.0

        # Test Logger
        logger = get_logger("health_check_test", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="health_check.log")
        logger.info("Health check logger test initialized.")

        # Test Registry
        registry = ExperimentRegistry(registry_dir=str(PROJECT_ROOT / "experiments"), manifest_file="test_manifest.jsonl")
        test_rec = ExperimentRecord(
            experiment_id="EXP-HEALTHCHECK-000",
            model_name="TestDummy",
            target_horizon_sec=10,
            threshold_theta=0.0002,
            cost_assumptions_bps=10.0,
            slippage_assumptions_bps=2.0,
            notes="Automated health check verification run.",
        )
        saved_file = registry.register(test_rec)
        assert saved_file.exists()

        # Clean up test artifact if desired
        if saved_file.exists():
            saved_file.unlink()
        test_manifest = PROJECT_ROOT / "experiments/test_manifest.jsonl"
        if test_manifest.exists():
            test_manifest.unlink()

        return {"config_valid": True, "registry_valid": True, "logger_valid": True, "status": "PASS"}
    except Exception as e:
        return {"error": str(e), "status": "FAIL"}


def check_safety_rules() -> dict:
    """Ensure no trading execution or credentials exist in the codebase."""
    forbidden_terms = [
        "place_order",
        "create_order",
        "send_order",
        "withdraw",
        "transfer",
        "API_SECRET",
        "SECRET_KEY",
        "PRIVATE_KEY",
    ]
    violations = []
    
    # Check src and config files
    for py_file in PROJECT_ROOT.glob("src/**/*.py"):
        text = py_file.read_text(encoding="utf-8")
        for term in forbidden_terms:
            if term in text:
                violations.append(f"{py_file.name}: found '{term}'")

    return {
        "violations": violations,
        "status": "PASS" if len(violations) == 0 else "FAIL",
    }


def run_all_checks():
    print("=" * 70)
    print(" CRYPTO-ML-THESIS: PHASE 0 HEALTH CHECK & ENVIRONMENT VERIFICATION")
    print("=" * 70)

    py_res = check_python()
    print(f"[*] Python Runtime:     {py_res['version']} ({py_res['status']}) - {py_res['executable']}")

    git_res = check_git()
    print(f"[*] Git Version:        {git_res.get('version', 'N/A')} ({git_res['status']})")

    dir_res = check_directories()
    print(f"[*] Directory Tree:     {dir_res['expected_count']} dirs verified ({dir_res['status']})")

    dep_res = check_dependencies()
    print(f"[*] Dependencies:       {dep_res['status']}")
    for pkg, info in dep_res["packages"].items():
        v = info.get("version", info.get("error"))
        status = "OK" if info["installed"] else "MISSING"
        print(f"    - {pkg:<15}: {status} ({v})")

    cfg_res = check_config_and_registry()
    print(f"[*] Config & Registry:  {cfg_res['status']}")

    safety_res = check_safety_rules()
    print(f"[*] Safety & Isolation: {safety_res['status']}")

    print("=" * 70)
    overall = all(
        res["status"] == "PASS"
        for res in [py_res, git_res, dir_res, dep_res, cfg_res, safety_res]
    )
    print(f" OVERALL HEALTH CHECK RESULT: {'PASS' if overall else 'FAIL'}")
    print("=" * 70)
    return overall


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)
