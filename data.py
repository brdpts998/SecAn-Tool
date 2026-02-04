"""Data access and cleaning utilities for financial statements and market data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class CompanyData:
    """Container for cleaned financial data."""

    revenue: pd.Series
    operating_income: pd.Series
    free_cash_flow: pd.Series
    balance_sheet: pd.DataFrame
    market_history: pd.DataFrame
    info: dict


def _clean_statement(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned statement with years in ascending order.

    Assumption: yfinance returns annual data with columns as period end dates.
    We transpose to have years as the index and coerce values to numeric.
    """

    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy().T
    cleaned.index = pd.to_datetime(cleaned.index).year
    cleaned = cleaned.apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.sort_index()
    return cleaned


def _safe_series(df: pd.DataFrame, key: str) -> pd.Series:
    if key not in df.columns:
        return pd.Series(dtype=float)
    return df[key].dropna()


def _infer_free_cash_flow(cashflow: pd.DataFrame) -> pd.Series:
    """Infer free cash flow if not explicitly provided.

    Assumption: Free Cash Flow = Operating Cash Flow - Capital Expenditures.
    This is explicitly documented so it is not an implicit assumption.
    """

    operating_cf = _safe_series(cashflow, "Total Cash From Operating Activities")
    capex = _safe_series(cashflow, "Capital Expenditures")
    if operating_cf.empty or capex.empty:
        return pd.Series(dtype=float)
    return (operating_cf - capex).dropna()


def normalize_series(series: pd.Series) -> pd.Series:
    """Normalize a series to an index base 100.

    Assumption: the first valid value becomes 100 to show relative growth.
    """

    series = series.dropna()
    if series.empty:
        return series
    base = series.iloc[0]
    if base == 0:
        return series
    return (series / base) * 100


def fetch_company_data(ticker: str, price_period: str = "5y") -> CompanyData:
    """Download financial statements and market data for a ticker."""

    company = yf.Ticker(ticker)
    income_statement = _clean_statement(company.financials)
    cashflow_statement = _clean_statement(company.cashflow)
    balance_sheet = _clean_statement(company.balance_sheet)
    market_history = company.history(period=price_period, auto_adjust=False)
    info = company.info or {}

    revenue = _safe_series(income_statement, "Total Revenue")
    operating_income = _safe_series(income_statement, "Operating Income")

    free_cash_flow = _safe_series(cashflow_statement, "Free Cash Flow")
    if free_cash_flow.empty:
        free_cash_flow = _infer_free_cash_flow(cashflow_statement)

    return CompanyData(
        revenue=revenue,
        operating_income=operating_income,
        free_cash_flow=free_cash_flow,
        balance_sheet=balance_sheet,
        market_history=market_history,
        info=info,
    )


def latest_net_debt(balance_sheet: pd.DataFrame) -> Optional[float]:
    """Compute net debt from the most recent balance sheet.

    Assumption: Net Debt = Total Debt - Cash And Cash Equivalents.
    If fields are missing, returns None to avoid hidden assumptions.
    """

    if balance_sheet.empty:
        return None

    latest = balance_sheet.iloc[-1]
    total_debt = latest.get("Total Debt")
    cash = latest.get("Cash And Cash Equivalents")
    if pd.isna(total_debt) or pd.isna(cash):
        return None
    return float(total_debt - cash)

