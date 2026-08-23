"""Expected-Value (NetEV) Decision Engine.

Decouples statistical ML probability estimation from economic trading decisions.
Computes for every candidate trade:
- Win, Flat, Loss probabilities: P(UP), P(FLAT), P(DOWN)
- Expected Gain, Expected Loss, and Expected Flat Outcome (=0.0)
- Gross Expected Value: P(UP)*Gain - P(DOWN)*Loss + P(FLAT)*0
- Total Expected Transaction Costs: Fees + Spread + Slippage
- Net Expected Value: NetEV = GrossEV - Costs
- Execution gate based on configurable economic thresholds
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class DecisionThresholds:
    """Configurable decision rules and risk thresholds for trade approval."""
    min_net_ev: float = 0.0001           # Minimum required NetEV (e.g. 1 bps = 0.0001)
    min_win_prob: float = 0.35           # Minimum required win probability
    default_target_return: float = 0.0002 # Baseline return target theta (2 bps)
    gain_multiplier: float = 1.0         # Multiplier on target payoff
    loss_multiplier: float = 1.0         # Multiplier on stop-loss risk
    allow_short: bool = False            # Spot trading only


@dataclass
class ExpectedValueMetrics:
    """Complete economic breakdown for a candidate market order."""
    direction: str                       # 'BUY', 'SELL', or 'HOLD'
    prob_win: float                      # P(UP)
    prob_loss: float                     # P(DOWN)
    expected_gain: float
    expected_loss: float
    gross_ev: float
    fee_cost: float
    spread_cost: float
    slippage_cost: float
    total_cost: float
    net_ev: float
    trade_approved: bool
    prob_flat: float = 0.0               # P(FLAT)
    rejection_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExpectedValueEngine:
    """
    Evaluates candidate trade signals against rigorous expected value and transaction cost models.
    """

    def __init__(
        self,
        thresholds: DecisionThresholds = DecisionThresholds(),
        taker_fee_bps: float = 10.0,
        fixed_slippage_bps: float = 2.0,
    ):
        self.thresholds = thresholds
        self.taker_fee_bps = taker_fee_bps
        self.fixed_slippage_bps = fixed_slippage_bps

    def evaluate_candidate_trade(
        self,
        p_down: float,
        p_flat: float,
        p_up: float,
        spread_pct: float = 0.00005,
        rolling_volatility: Optional[float] = None,
        expected_flat_outcome: float = 0.0,
    ) -> ExpectedValueMetrics:
        """
        Evaluate a single timestamp candidate trade opportunity.
        
        Mathematical Formulation:
        - Win condition for Long: P(UP) * ExpectedGain
        - Loss condition for Long: P(DOWN) * ExpectedLoss
        - Flat condition for Long: P(FLAT) * ExpectedFlatOutcome (default 0.0)
        - GrossEV = (P(UP) * ExpectedGain) - (P(DOWN) * ExpectedLoss) + (P(FLAT) * ExpectedFlatOutcome)
        - NetEV = GrossEV - TransactionCosts (Round-trip fees + spread + round-trip slippage)
        
        Args:
            p_down: Model predicted probability P(DOWN).
            p_flat: Model predicted probability P(FLAT).
            p_up: Model predicted probability P(UP).
            spread_pct: Half or full spread percentage (spread / mid).
            rolling_volatility: Optional dynamic volatility estimate for payoff scaling.
            expected_flat_outcome: Expected return for FLAT state (default 0.0).
            
        Returns:
            ExpectedValueMetrics containing full EV and cost breakdown.
        """
        prob_win = float(np.clip(p_up, 0.0, 1.0))
        prob_loss = float(np.clip(p_down, 0.0, 1.0))
        prob_flat_val = float(np.clip(p_flat, 0.0, 1.0))

        # Expected gain and loss payoff scaling
        base_payoff = self.thresholds.default_target_return
        if rolling_volatility is not None and rolling_volatility > 0:
            # Payoff scales with local volatility regime
            expected_gain = float(max(base_payoff, rolling_volatility) * self.thresholds.gain_multiplier)
            expected_loss = float(max(base_payoff, rolling_volatility) * self.thresholds.loss_multiplier)
        else:
            expected_gain = float(base_payoff * self.thresholds.gain_multiplier)
            expected_loss = float(base_payoff * self.thresholds.loss_multiplier)

        # Gross Expected Value: P(UP)*Gain - P(DOWN)*Loss + P(FLAT)*0
        gross_ev = float(
            (prob_win * expected_gain)
            - (prob_loss * expected_loss)
            + (prob_flat_val * expected_flat_outcome)
        )

        # Transaction Costs (Round-trip taker fee + full spread + round-trip slippage)
        # 1. Round-trip Taker Fees (entry fee + exit fee)
        fee_cost = float((2.0 * self.taker_fee_bps) / 10000.0)
        # 2. Spread Cost (crossing half-spread on entry taker + half-spread on exit taker = full spread)
        spread_cost = float(max(0.0, spread_pct))
        # 3. Execution Slippage Cost (round-trip)
        slippage_cost = float((2.0 * self.fixed_slippage_bps) / 10000.0)

        total_cost = fee_cost + spread_cost + slippage_cost
        net_ev = gross_ev - total_cost

        # Decision Rule
        trade_approved = False
        rejection_reason = None

        if prob_win < self.thresholds.min_win_prob:
            rejection_reason = f"Win probability ({prob_win:.4f}) below minimum threshold ({self.thresholds.min_win_prob:.4f})"
        elif net_ev < self.thresholds.min_net_ev:
            if gross_ev <= 0:
                rejection_reason = f"Negative or zero Gross EV ({gross_ev*10000:.2f} bps)"
            else:
                rejection_reason = (
                    f"Transaction costs ({total_cost*10000:.2f} bps) exceed Gross EV ({gross_ev*10000:.2f} bps), "
                    f"resulting in NetEV ({net_ev*10000:.2f} bps) < threshold ({self.thresholds.min_net_ev*10000:.2f} bps)"
                )
        else:
            trade_approved = True

        direction = "BUY" if trade_approved else "HOLD"

        return ExpectedValueMetrics(
            direction=direction,
            prob_win=round(prob_win, 4),
            prob_loss=round(prob_loss, 4),
            prob_flat=round(prob_flat_val, 4),
            expected_gain=round(expected_gain, 6),
            expected_loss=round(expected_loss, 6),
            gross_ev=round(gross_ev, 6),
            fee_cost=round(fee_cost, 6),
            spread_cost=round(spread_cost, 6),
            slippage_cost=round(slippage_cost, 6),
            total_cost=round(total_cost, 6),
            net_ev=round(net_ev, 6),
            trade_approved=trade_approved,
            rejection_reason=rejection_reason,
        )

    def evaluate_batch(
        self,
        probabilities: np.ndarray,
        spread_pcts: Union[np.ndarray, float] = 0.00005,
        rolling_volatilities: Optional[np.ndarray] = None,
    ) -> List[ExpectedValueMetrics]:
        """
        Evaluate candidate trades across a batch matrix of probabilities [P(DOWN), P(FLAT), P(UP)].
        """
        n = len(probabilities)
        if isinstance(spread_pcts, float):
            spreads = np.full(n, spread_pcts)
        else:
            spreads = np.asarray(spread_pcts)

        results = []
        for i in range(n):
            p_down = probabilities[i, 0]
            p_flat = probabilities[i, 1]
            p_up = probabilities[i, 2]
            sp = spreads[i]
            vol = rolling_volatilities[i] if rolling_volatilities is not None else None

            res = self.evaluate_candidate_trade(
                p_down=p_down,
                p_flat=p_flat,
                p_up=p_up,
                spread_pct=sp,
                rolling_volatility=vol,
            )
            results.append(res.to_dict())
        return pd.DataFrame(results)
