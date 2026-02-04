"""Forecasting and valuation utilities for DCF analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


@dataclass
class ForecastInputs:
    """Explicit assumptions used to build the forecast."""

    revenue_growth_rates: Iterable[float]
    operating_margin: float
    fcf_margin: float
    terminal_growth_rate: float


@dataclass
class DCFInputs:
    """Inputs for discounted cash flow valuation."""

    wacc: float
    shares_outstanding: float
    net_debt: float


def build_forecast(
    revenue: pd.Series,
    operating_income: pd.Series,
    free_cash_flow: pd.Series,
    inputs: ForecastInputs,
    years: int = 5,
) -> pd.DataFrame:
    """Build a 5-year forecast for revenue, operating income, and free cash flow.

    Assumptions are explicit and passed via ForecastInputs. Each margin is held
    constant across the forecast horizon for transparency.
    """

    if revenue.empty:
        raise ValueError("Revenue history is required for the forecast.")

    last_revenue = float(revenue.dropna().iloc[-1])
    growth_rates = list(inputs.revenue_growth_rates)
    if len(growth_rates) != years:
        raise ValueError("Provide an explicit revenue growth rate for each year.")

    forecast_years = [int(revenue.index.max()) + i for i in range(1, years + 1)]
    projected_revenue = []
    current_revenue = last_revenue
    for rate in growth_rates:
        current_revenue *= 1 + rate
        projected_revenue.append(current_revenue)

    operating_income_forecast = [rev * inputs.operating_margin for rev in projected_revenue]
    fcf_forecast = [rev * inputs.fcf_margin for rev in projected_revenue]

    return pd.DataFrame(
        {
            "Revenue": projected_revenue,
            "Operating Income": operating_income_forecast,
            "Free Cash Flow": fcf_forecast,
        },
        index=forecast_years,
    )


def dcf_valuation(
    free_cash_flow_forecast: pd.Series,
    inputs: DCFInputs,
    terminal_growth_rate: float,
) -> Tuple[float, float]:
    """Compute enterprise and equity value using a DCF model.

    Assumptions:
    - Terminal value uses the Gordon Growth model.
    - Net debt is subtracted to arrive at equity value.
    """

    years = np.arange(1, len(free_cash_flow_forecast) + 1)
    discount_factors = 1 / (1 + inputs.wacc) ** years
    discounted_fcf = free_cash_flow_forecast.values * discount_factors

    terminal_fcf = free_cash_flow_forecast.values[-1] * (1 + terminal_growth_rate)
    terminal_value = terminal_fcf / (inputs.wacc - terminal_growth_rate)
    discounted_terminal_value = terminal_value * discount_factors[-1]

    enterprise_value = discounted_fcf.sum() + discounted_terminal_value
    equity_value = enterprise_value - inputs.net_debt

    return float(enterprise_value), float(equity_value)


def sensitivity_table(
    free_cash_flow_forecast: pd.Series,
    base_inputs: DCFInputs,
    wacc_range: Iterable[float],
    terminal_growth_range: Iterable[float],
) -> pd.DataFrame:
    """Generate a WACC x terminal growth sensitivity table."""

    results: Dict[Tuple[float, float], float] = {}
    for wacc in wacc_range:
        for growth in terminal_growth_range:
            enterprise_value, equity_value = dcf_valuation(
                free_cash_flow_forecast=free_cash_flow_forecast,
                inputs=DCFInputs(wacc=wacc, shares_outstanding=base_inputs.shares_outstanding, net_debt=base_inputs.net_debt),
                terminal_growth_rate=growth,
            )
            intrinsic_value = equity_value / base_inputs.shares_outstanding
            results[(wacc, growth)] = intrinsic_value

    table = pd.DataFrame(
        {
            (wacc, growth): value
            for (wacc, growth), value in results.items()
        },
        index=["Intrinsic Value"],
    ).T

    table.index = pd.MultiIndex.from_tuples(table.index, names=["WACC", "Terminal Growth"])
    return table.unstack(level="Terminal Growth")["Intrinsic Value"]

