"""Live Paper Trading Health & Risk Telemetry Monitor.

Monitors real-time operational safety:
- Data freshness / staleness
- Model availability and inference readiness
- Feature validity (NaN/Inf bounds checking)
- Inference latency (ms)
- Exception tracking
- Paper portfolio risk & circuit breakers
- Hard emergency shutdown mechanism
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HealthStatus:
    """Real-time health telemetry snapshot."""
    timestamp_utc: str
    is_healthy: bool
    data_freshness_ms: float
    model_available: bool
    features_valid: bool
    prediction_latency_ms: float
    exceptions_count: int
    portfolio_equity: float
    circuit_breaker_triggered: bool
    emergency_shutdown_active: bool
    status_message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HealthMonitor:
    """
    Continuous telemetry watchdog and circuit-breaker for live paper execution.
    """

    def __init__(
        self,
        max_staleness_ms: float = 2000.0,
        max_latency_ms: float = 100.0,
        max_drawdown_pct: float = 5.0,
        max_consecutive_losses: int = 5,
    ):
        self.max_staleness_ms = max_staleness_ms
        self.max_latency_ms = max_latency_ms
        self.max_drawdown_pct = max_drawdown_pct
        self.max_consecutive_losses = max_consecutive_losses

        self.exceptions_log: List[str] = []
        self.emergency_shutdown_flag = False
        self.circuit_breaker_triggered = False
        self.consecutive_losses = 0
        self.peak_equity = 100.0

    def trigger_emergency_shutdown(self, reason: str = "Manual Emergency Kill Switch Activated"):
        """Hard emergency shutdown halting all paper trading loops immediately."""
        self.emergency_shutdown_flag = True
        self.circuit_breaker_triggered = True
        self.exceptions_log.append(f"EMERGENCY SHUTDOWN TRIGGERED: {reason}")

    def record_exception(self, exc: Exception, context: str = ""):
        """Log an exception in the operational telemetry."""
        msg = f"[{context}] {type(exc).__name__}: {str(exc)}"
        self.exceptions_log.append(msg)

    def check_health(
        self,
        last_data_ts_ms: int,
        model_available: bool,
        feature_dict: Dict[str, float],
        prediction_latency_ms: float,
        current_equity: float,
        is_live_stream: bool = True,
    ) -> HealthStatus:
        """
        Evaluate full operational health and check circuit breakers.
        """
        now_ms = int(time.time() * 1000)
        staleness_ms = max(0.0, float(now_ms - last_data_ts_ms)) if (last_data_ts_ms > 0 and is_live_stream) else 0.0

        # 1. Check feature validity (No NaNs, No Infs)
        features_valid = True
        for k, v in feature_dict.items():
            if v is None or np.isnan(v) or np.isinf(v):
                features_valid = False
                break

        # 2. Check drawdown circuit breaker
        self.peak_equity = max(self.peak_equity, current_equity)
        current_dd_pct = ((self.peak_equity - current_equity) / self.peak_equity) * 100.0
        if current_dd_pct >= self.max_drawdown_pct:
            self.circuit_breaker_triggered = True
            self.emergency_shutdown_flag = True
            self.exceptions_log.append(f"CIRCUIT BREAKER: Max drawdown breached ({current_dd_pct:.2f}% >= {self.max_drawdown_pct:.2f}%)")

        # 3. Overall health assessment
        staleness_ok = (not is_live_stream) or (self.max_staleness_ms <= 0) or (staleness_ms <= self.max_staleness_ms) or (last_data_ts_ms == 0)
        is_healthy = (
            not self.emergency_shutdown_flag
            and model_available
            and features_valid
            and staleness_ok
            and prediction_latency_ms <= self.max_latency_ms
        )

        status_msg = "HEALTHY" if is_healthy else "DEGRADED / ACTION_REQUIRED"
        if self.emergency_shutdown_flag:
            status_msg = "EMERGENCY_SHUTDOWN_ACTIVE"
        elif not features_valid:
            status_msg = "INVALID_FEATURES_DETECTED"
        elif not model_available:
            status_msg = "MODEL_UNAVAILABLE"

        import pandas as pd
        ts_utc = pd.Timestamp.now("UTC").isoformat()

        return HealthStatus(
            timestamp_utc=ts_utc,
            is_healthy=is_healthy,
            data_freshness_ms=round(staleness_ms, 2),
            model_available=model_available,
            features_valid=features_valid,
            prediction_latency_ms=round(prediction_latency_ms, 2),
            exceptions_count=len(self.exceptions_log),
            portfolio_equity=round(current_equity, 4),
            circuit_breaker_triggered=self.circuit_breaker_triggered,
            emergency_shutdown_active=self.emergency_shutdown_flag,
            status_message=status_msg,
        )


import numpy as np
