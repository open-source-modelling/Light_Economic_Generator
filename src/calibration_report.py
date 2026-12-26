"""
Writes the calibration report as a single HTML file, in the same style as the validation report.
"""
import html
from datetime import datetime
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from calibration import Calibration, HISTORY_FILE, MEAN_REVERSION_GRID, MINIMUM_MATURITY, NUM_RESAMPLES, calculate_spot_rate_volatility
from term_structure import calculate_zero_coupon_price
from validation_report import BLUE, INK, GREY, STYLE, new_chart, write_chart, write_status, write_table, write_text
from validation_tools import build_rate_model, normal_quantile

METHOD = rf"""
In the Hull-White model, the short rate $r$ is the only source of randomness:

$$dr = (\theta(t) - a \, r) \, dt + \sigma \, dW$$

The function $\theta(t)$ is fitted to the EIOPA curve by the generator. The user has to choose the other two parameters:

- $\sigma$ is the volatility of the short rate: how much it moves in a year.
- $a$ is the mean reversion speed: how fast a movement fades out. A large $a$ means that long rates move much less than short rates.

A movement of the short rate also moves the spot rate with maturity $\tau$, by the factor $B(\tau)/\tau$. The yearly volatility of this spot rate is therefore:

$$\mathrm{{vol}}(\tau) = \sigma \, \frac{{1 - e^{{-a \tau}}}}{{a \, \tau}}$$

The calibration measures how much the published EIOPA spot rates moved from month to month. The standard deviation of these changes, multiplied by $\sqrt{{12}}$, is the observed yearly volatility. The parameters $a$ and $\sigma$ are chosen so that the formula is as close as possible to the observed values, with least squares.

Only maturities from {MINIMUM_MATURITY} years up to the last maturity with market data are used. Shorter rates follow the decisions of the central bank, and longer rates are extrapolated by EIOPA.
"""

LIMITS = f"""
- **The parameters are not market consistent.** They describe how rates moved in the past, and not the prices of options today. A valuation under Solvency II needs asset prices that are consistent with financial markets, which is normally tested with the prices of swaptions.
- **The result depends on the chosen period.** There is no correct length of the history. The choice is an expert judgement that should be documented.
- **One source of randomness.** In the model, all rates move in the same direction at the same time. Real curves also change their slope.
- **Constant parameters.** The model has the same volatility in every future year.
- **The history file.** The rates in `{HISTORY_FILE}` are not checked against EIOPA.
"""


def draw_volatility(calibration: Calibration, current: dict) -> Figure:
    figure, axes = new_chart("Volatility of the spot rates", "Maturity (years)", "Volatility per year")
    maturities = np.linspace(1, calibration.maturities[-1], 100)
    axes.plot(calibration.maturities, calibration.observed, color=BLUE, linestyle="none", marker="o", markersize=6, label="Observed")
    axes.plot(maturities, calculate_spot_rate_volatility(calibration.a, calibration.sigma, maturities), color=BLUE, linewidth=2, label="Suggested parameters")
    axes.plot(maturities, calculate_spot_rate_volatility(current["a"], current["sigma"], maturities), color=GREY, linewidth=1.5, linestyle="--", label="Parameters.csv")
    axes.set_ylim(bottom=0)
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    return figure


def draw_error(calibration: Calibration) -> Figure:
    figure, axes = new_chart("Error of the fit for every a", "Mean reversion speed a", "Typical error (bps)")
    shown = MEAN_REVERSION_GRID <= max(0.2, 1.5 * calibration.a)
    axes.plot(MEAN_REVERSION_GRID[shown], calibration.errors[shown] * 1e4, color=BLUE, linewidth=2, label="Error with the best sigma")
    axes.axvline(calibration.a, color=INK, linewidth=1, linestyle="--", label="Suggested a")
    axes.set_ylim(bottom=0)
    return figure


def write_short_rate_table(calibration: Calibration, modeling_parameters: dict, curve_parameters: dict) -> str:
    """Range of the short rate in the scenarios, with the current and with the suggested parameters."""
    zero_coupon_price = lambda t: calculate_zero_coupon_price(t, curve_parameters["target_maturities"], curve_parameters["calibration_vector"],
                                                              curve_parameters["ultimate_forward_rate"], curve_parameters["convergence_speed"])
    end_time = float(modeling_parameters["end_time"])
    years = np.array([year for year in [1.0, 10.0, 20.0, 30.0] if year < end_time] + [end_time])
    suggested = {**modeling_parameters, "a": calibration.a, "sigma": calibration.sigma}
    columns = [[f"{year:g}" for year in years]]
    for parameters in [modeling_parameters, suggested]:
        model = build_rate_model(parameters, zero_coupon_price)
        mean, deviation = model["mean"](years), np.sqrt(model["variance"](years))
        low, high = mean + deviation * normal_quantile([[0.05], [0.95]])
        columns += [[f"{rate:.1%}" for rate in mean], [f"{a:.1%} to {b:.1%}" for a, b in zip(low, high)]]
    return write_table(["Year", "Parameters.csv: average", "90% of the scenarios", "Suggested: average", "90% of the scenarios"], list(zip(*columns)))


def write_run(number: int, calibration: Calibration, modeling_parameters: dict, curve_parameters: dict) -> str:
    c = calibration
    lowest = " (lowest value tried)" if c.a_range[0] == MEAN_REVERSION_GRID[0] else ""
    current = calculate_spot_rate_volatility(modeling_parameters["a"], modeling_parameters["sigma"], c.maturities)
    parts = [f"<h2>{number} {html.escape(c.name)}, {html.escape(c.country)}</h2><section><h3>Suggested parameters</h3>",
             write_text(f"Based on {len(c.dates)} monthly changes from {c.dates[0]} to {c.dates[-1]}."),
             write_table(["Parameter", "Parameters.csv", "Suggested", "90% range"],
                         [["a", f"{modeling_parameters['a']:g}", f"{c.a:.3f}", "chosen by the user" if c.a_is_fixed else f"{c.a_range[0]:.3f}{lowest} to {c.a_range[1]:.3f}"],
                          ["sigma", f"{modeling_parameters['sigma']:g}", f"{c.sigma:.4f}", f"{c.sigma_range[0]:.4f} to {c.sigma_range[1]:.4f}"]])]
    parts += [f"<p>{write_status('WARNING')} {html.escape(warning)}</p>" for warning in c.warnings]
    parts.append("</section><section><h3>Fit</h3>" + write_text("Yearly volatility of the spot rates in basis points (1 bp = 0.01%). The dots in the chart should be close to the solid line.")
                 + write_table(["Maturity (years)", "Observed", "Suggested parameters", "Difference", "Parameters.csv"],
                               [[int(maturity), *(round(float(value) * 1e4, 1) for value in values)]
                                for maturity, *values in zip(c.maturities, c.observed, c.fitted, c.fitted - c.observed, current)])
                 + f'<div class="charts">{write_chart(draw_volatility(c, modeling_parameters), "Volatility of the spot rates")}{write_chart(draw_error(c), "Error of the fit")}</div></section>')
    parts.append("<section><h3>How certain is the result?</h3>"
                 + write_text(f"The 90% range above comes from repeating the fit {NUM_RESAMPLES} times, each time with months drawn at random from the same history. "
                              "It does not show how much the result depends on the period. The next table repeats the fit for several periods that end in the same month.\n\n"
                              "Many pairs of $a$ and $\\sigma$ can fit almost equally well. If the line in the right chart is flat, the data says little about $a$.")
                 + write_table(["History", "a", "sigma"], [[period, f"{a:.3f}", f"{sigma:.4f}"] for period, a, sigma in c.periods]) + "</section>")
    parts.append("<section><h3>What the parameters mean for the scenarios</h3>"
                 + write_text("The short rate in the scenarios, calculated with the closed formula. With a small $a$, movements hardly fade out, so the range becomes very wide after many years. "
                              "The average also rises, because the model has to add $\\sigma^2 B(t)^2/2$ to the forward rate to reproduce the EIOPA curve. "
                              "If this range is not plausible for your purpose, choose a larger $a$ with the option `--a`, and only $\\sigma$ is estimated.")
                 + write_short_rate_table(c, modeling_parameters, curve_parameters) + "</section>")
    return "".join(parts)


def write_calibration_report(calibrations: list, model_inputs: list, report_file: str) -> None:
    """
    Writes the report as a single HTML file.

    Args:
        calibrations (list): one Calibration per Hull-White run.
        model_inputs (list): [modeling_parameters, curve_parameters] of the same runs.
        report_file (str): path of the report.
    """
    summary = [[c.name, c.country, f"{c.a:.3f}", f"{c.sigma:.4f}", str(len(c.warnings))] for c in calibrations]
    parts = [f'<h1>Calibration report</h1><p class="small">Light Economic Generator, {datetime.now():%d %B %Y, %H:%M}</p>',
             '<p class="verdict WARNING"><b>Not market consistent.</b> These Hull-White parameters are estimated from past EIOPA curves, and not from the prices of options.</p>',
             "<section><h3>Overview</h3>" + write_table(["Run", "Country", "a", "sigma", "Warnings"], summary)
             + write_text("To use the values, enter them in `data/Parameters.csv`. The calibration does not change this file.") + "</section>",
             f"<h2>1 Method</h2><section>{write_text(METHOD)}</section>"]
    parts += [write_run(number, calibration, *model_input) for number, (calibration, model_input) in enumerate(zip(calibrations, model_inputs), start=2)]
    parts.append(f"<h2>{len(calibrations) + 2} Limits</h2><section>{write_text(LIMITS)}</section>")
    with open(report_file, "w", encoding="utf-8") as file:
        file.write(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Calibration report</title><style>{STYLE}</style></head><body>{"".join(parts)}</body></html>')
