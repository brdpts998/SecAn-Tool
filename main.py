"""Main entry point for the valuation script."""

from __future__ import annotations

import argparse
from typing import List

import numpy as np

from data import CompanyData, fetch_company_data, latest_net_debt, normalize_series
from valuation import DCFInputs, ForecastInputs, build_forecast, dcf_valuation, sensitivity_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DCF valuation model.")
    parser.add_argument("ticker", help="Ticker symbol (e.g., AAPL).")
    parser.add_argument("--wacc", type=float, default=0.09, help="Discount rate (WACC).")
    parser.add_argument(
        "--terminal-growth",
        type=float,
        default=0.025,
        help="Terminal growth rate for Gordon Growth model.",
    )
    parser.add_argument(
        "--growth-rates",
        type=float,
        nargs=5,
        default=[0.05, 0.04, 0.03, 0.03, 0.03],
        help="Explicit 5-year revenue growth assumptions (five values).",
    )
    parser.add_argument(
        "--operating-margin",
        type=float,
        default=0.20,
        help="Operating income margin assumption.",
    )
    parser.add_argument(
        "--fcf-margin",
        type=float,
        default=0.15,
        help="Free cash flow margin assumption.",
    )
    parser.add_argument(
        "--sensitivity-wacc",
        type=float,
        nargs=5,
        default=[0.08, 0.09, 0.10, 0.11, 0.12],
        help="WACC values for sensitivity table (five values).",
    )
    parser.add_argument(
        "--sensitivity-growth",
        type=float,
        nargs=5,
        default=[0.01, 0.02, 0.025, 0.03, 0.035],
        help="Terminal growth values for sensitivity table (five values).",
    )
    return parser.parse_args()


def explain_assumptions(args: argparse.Namespace) -> None:
    print("Assunzioni esplicite usate nel modello:")
    print(f"- WACC (tasso di sconto): {args.wacc:.2%}")
    print(f"- Terminal growth rate: {args.terminal_growth:.2%}")
    print(f"- Crescita ricavi per 5 anni: {args.growth_rates}")
    print(f"- Margine operativo costante: {args.operating_margin:.2%}")
    print(f"- Margine FCF costante: {args.fcf_margin:.2%}")
    print(
        "- Net debt calcolato come Total Debt - Cash And Cash Equivalents, se disponibile."
    )
    print("- FCF calcolato come Operating Cash Flow - Capex se non fornito.")


def ensure_required_info(company_data: CompanyData) -> float:
    shares_outstanding = company_data.info.get("sharesOutstanding")
    if not shares_outstanding:
        raise ValueError("sharesOutstanding non disponibile per il ticker selezionato.")
    return float(shares_outstanding)


def print_normalized_series(company_data: CompanyData) -> None:
    print("\nSerie storiche normalizzate (base 100):")
    print("Ricavi:", normalize_series(company_data.revenue).to_dict())
    print("Reddito operativo:", normalize_series(company_data.operating_income).to_dict())
    print("Free cash flow:", normalize_series(company_data.free_cash_flow).to_dict())


def main() -> None:
    args = parse_args()
    company_data = fetch_company_data(args.ticker)

    explain_assumptions(args)
    print_normalized_series(company_data)

    shares_outstanding = ensure_required_info(company_data)
    net_debt_value = latest_net_debt(company_data.balance_sheet)
    if net_debt_value is None:
        raise ValueError(
            "Impossibile calcolare il net debt per il ticker selezionato; "
            "verificare i dati di bilancio."
        )

    forecast_inputs = ForecastInputs(
        revenue_growth_rates=args.growth_rates,
        operating_margin=args.operating_margin,
        fcf_margin=args.fcf_margin,
        terminal_growth_rate=args.terminal_growth,
    )

    forecast = build_forecast(
        revenue=company_data.revenue,
        operating_income=company_data.operating_income,
        free_cash_flow=company_data.free_cash_flow,
        inputs=forecast_inputs,
    )

    dcf_inputs = DCFInputs(
        wacc=args.wacc,
        shares_outstanding=shares_outstanding,
        net_debt=net_debt_value,
    )

    enterprise_value, equity_value = dcf_valuation(
        free_cash_flow_forecast=forecast["Free Cash Flow"],
        inputs=dcf_inputs,
        terminal_growth_rate=args.terminal_growth,
    )

    intrinsic_value = equity_value / shares_outstanding

    print("\nRisultati DCF:")
    print(f"- Enterprise Value: {enterprise_value:,.2f}")
    print(f"- Equity Value: {equity_value:,.2f}")
    print(f"- Valore intrinseco per azione: {intrinsic_value:,.2f}")

    table = sensitivity_table(
        free_cash_flow_forecast=forecast["Free Cash Flow"],
        base_inputs=dcf_inputs,
        wacc_range=args.sensitivity_wacc,
        terminal_growth_range=args.sensitivity_growth,
    )

    print("\nSensitivity table (valore intrinseco per azione):")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
