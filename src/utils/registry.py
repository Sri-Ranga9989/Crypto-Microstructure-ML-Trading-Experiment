"""Experiment Registry & Manifest Tracker.

Implements immutable trial recording to ensure full research reproducibility.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from pydantic import BaseModel, Field


class ExperimentRecord(BaseModel):
    """Complete metadata for an individual research experiment."""
    experiment_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data_version: str = "1.0.0"
    feature_version: str = "1.0.0"
    target_version: str = "1.0.0"
    model_name: str
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    target_horizon_sec: int
    threshold_theta: float
    cost_assumptions_bps: float
    slippage_assumptions_bps: float
    train_period: Dict[str, Any] = Field(default_factory=dict)
    val_period: Dict[str, Any] = Field(default_factory=dict)
    test_period: Dict[str, Any] = Field(default_factory=dict)
    features_used: List[str] = Field(default_factory=list)
    random_seed: int = 42
    metrics: Dict[str, Any] = Field(default_factory=dict)
    notes: Optional[str] = None


class ExperimentRegistry:
    """Manages appending and querying experiment runs without overwriting past results."""

    def __init__(self, registry_dir: str = "experiments", manifest_file: str = "manifest.jsonl"):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / manifest_file

    def register(self, record: ExperimentRecord) -> Path:
        """
        Append a new experiment record to the immutable manifest.
        
        Args:
            record: Validated ExperimentRecord.
            
        Returns:
            Path to the saved individual experiment JSON record.
        """
        # Save individual experiment record file
        exp_file = self.registry_dir / f"{record.experiment_id}.json"
        with open(exp_file, "w", encoding="utf-8") as f:
            json.dump(record.model_dump(), f, indent=2)
            
        # Append to manifest.jsonl
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.model_dump()) + "\n")
            
        return exp_file

    def list_experiments(self) -> List[Dict[str, Any]]:
        """List all experiments in the manifest."""
        if not self.manifest_path.exists():
            return []
        records = []
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def to_dataframe(self) -> pd.DataFrame:
        """Export all registered experiments as a flattened comparison DataFrame."""
        experiments = self.list_experiments()
        if not experiments:
            return pd.DataFrame()
        return pd.json_normalize(experiments)
