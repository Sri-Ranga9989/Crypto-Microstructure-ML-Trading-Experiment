"""Portfolio Accounting and Position Management for Spot Taker Trading.

Implements exact trade-level and portfolio-level P&L accounting reconciling:
- Entry/Exit expected prices
- Entry/Exit executed prices
- Entry/Exit transaction fees
- Entry/Exit execution slippage
- Exact cash flow equality: sum(trade net P&L) == portfolio net P&L
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class TradeRecord:
    """Detailed record for every simulated execution."""
    timestamp: int
    signal: str                     # 'BUY', 'SELL', 'EXIT'
    side: str                       # 'BUY' or 'SELL'
    quantity: float
    expected_price: float
    actual_simulated_execution_price: float
    fee: float
    slippage: float
    gross_pnl: float
    net_pnl: float
    portfolio_balance: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Portfolio:
    """
    Spot trading portfolio tracking cash, crypto inventory, fees, and mark-to-market PnL.
    Strictly forbids leverage, shorting, and margin borrowing.
    """

    def __init__(self, initial_capital: float = 100.0, currency: str = "INR"):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.position_qty = 0.0
        self.currency = currency

        # Position tracking state for open position
        self.position_cost_basis = 0.0        # Entry executed price
        self.position_expected_price = 0.0    # Entry expected price (best ask)
        self.position_entry_fee = 0.0         # Entry taker fee
        self.position_entry_slippage = 0.0    # Entry slippage dollar cost
        self.position_total_cash_invested = 0.0 # Total cash outflow for entry
        
        self.realized_gross_pnl = 0.0
        self.realized_net_pnl = 0.0
        self.total_fees_paid = 0.0
        self.total_slippage_paid = 0.0
        self.trades_history: List[TradeRecord] = []

    @property
    def is_in_position(self) -> bool:
        return self.position_qty > 1e-8

    def get_equity(self, current_bid_price: float) -> float:
        """Mark-to-market liquidation equity value."""
        if self.is_in_position:
            return self.cash + (self.position_qty * current_bid_price)
        return self.cash

    def execute_buy(
        self,
        timestamp: int,
        executed_price: float,
        expected_price: float,
        quantity: float,
        fee: float,
        slippage: float,
    ) -> TradeRecord:
        """
        Execute a spot market BUY order.
        """
        total_cost = (quantity * executed_price) + fee
        if total_cost > self.cash * 1.0001:
            # Scale down quantity to available cash
            quantity = (self.cash - fee) / executed_price if (self.cash - fee) > 0 else 0.0
            total_cost = (quantity * executed_price) + fee

        if quantity <= 0.0:
            raise ValueError(f"Insufficient cash ({self.cash}) to execute buy order.")

        self.cash -= total_cost
        self.position_qty += quantity
        self.position_cost_basis = executed_price
        self.position_expected_price = expected_price
        self.position_entry_fee = fee
        self.position_entry_slippage = slippage
        self.position_total_cash_invested = total_cost

        self.total_fees_paid += fee
        self.total_slippage_paid += slippage

        record = TradeRecord(
            timestamp=int(timestamp),
            signal="BUY",
            side="BUY",
            quantity=round(quantity, 8),
            expected_price=round(expected_price, 4),
            actual_simulated_execution_price=round(executed_price, 4),
            fee=round(fee, 6),
            slippage=round(slippage, 6),
            gross_pnl=0.0,
            net_pnl=0.0,
            portfolio_balance=round(self.cash + (self.position_qty * executed_price), 4),
        )
        self.trades_history.append(record)
        return record

    def execute_sell(
        self,
        timestamp: int,
        executed_price: float,
        expected_price: float,
        fee: float,
        slippage: float,
    ) -> TradeRecord:
        """
        Execute a spot market SELL order closing entire position.
        
        Exact P&L Reconciliation:
        - gross_pnl: (exit_expected_price - entry_expected_price) * qty (clean market move)
        - net_proceeds: (qty * exit_executed_price) - exit_fee
        - net_pnl: net_proceeds - entry_total_cash_invested
        - net_pnl == gross_pnl - total_fees - total_slippage
        """
        if not self.is_in_position:
            raise RuntimeError("Cannot execute SELL: no crypto inventory held in spot portfolio.")

        qty_sold = self.position_qty
        gross_proceeds = qty_sold * executed_price
        net_proceeds = gross_proceeds - fee

        # 1. Gross price PnL (market displacement before fees and slippage)
        gross_pnl = (expected_price - self.position_expected_price) * qty_sold
        
        # 2. Total round-trip costs
        round_trip_fees = self.position_entry_fee + fee
        round_trip_slippage = self.position_entry_slippage + slippage
        
        # 3. Exact cash flow net PnL
        net_pnl = net_proceeds - self.position_total_cash_invested

        # Sanity assertion of mathematical equivalence: Net = Gross - Fees - Slippage
        expected_net = gross_pnl - round_trip_fees - round_trip_slippage
        assert np.isclose(net_pnl, expected_net, atol=1e-5), (
            f"Accounting mismatch: net_pnl ({net_pnl}) != gross_pnl ({gross_pnl}) - fees ({round_trip_fees}) - slippage ({round_trip_slippage})"
        )

        self.cash += net_proceeds
        self.position_qty = 0.0
        self.position_cost_basis = 0.0
        self.position_expected_price = 0.0
        self.position_entry_fee = 0.0
        self.position_entry_slippage = 0.0
        self.position_total_cash_invested = 0.0

        self.total_fees_paid += fee
        self.total_slippage_paid += slippage
        self.realized_gross_pnl += gross_pnl
        self.realized_net_pnl += net_pnl

        record = TradeRecord(
            timestamp=int(timestamp),
            signal="EXIT",
            side="SELL",
            quantity=round(qty_sold, 8),
            expected_price=round(expected_price, 4),
            actual_simulated_execution_price=round(executed_price, 4),
            fee=round(fee, 6),
            slippage=round(slippage, 6),
            gross_pnl=round(gross_pnl, 6),
            net_pnl=round(net_pnl, 6),
            portfolio_balance=round(self.cash, 4),
        )
        self.trades_history.append(record)
        return record
