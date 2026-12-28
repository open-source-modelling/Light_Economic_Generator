"""
Writes the validation report as a single HTML file.

The report reads like a textbook. It starts with the overall result and an overview of all tests, explains the
notation once, and then has one short section per test: background, test and result. The text of
the sections comes from the docstrings in validation_tests.py.
"""
import html
import platform
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from report_tools import BLUE, INK, GREY, STATUS_SYMBOLS, STYLE, new_chart, write_chart, write_status, write_table, write_text
from validation_tests import CHAPTERS, read_section, validate_run, validate_all_runs
from validation_tools import Z_SCORE_MAX, TestResult

BASICS = rf"""
The report uses the same symbols everywhere:

| $r(t)$ | Short rate: the interest rate at time $t$ for a very short period. |
| $D(t)$ | Discount factor: the value today of 1 paid at time $t$, along one scenario. |
| $P(0,t)$ | Expected discount factor: the price today of a zero-coupon bond that pays 1 at time $t$. |
| $f(0,t)$ | Forward rate: the short rate at time $t$ that is implied by the prices of today. |
| $S(t)$ | Equity index, starting at 1. |
| $A(t)$ | Discounted asset: $D(t)/P(0,t)$ for Hull-White and Vasicek, $P(0,t) \, S(t)$ for Black-Scholes. Its average is 1. |
| $V(t)$ | Variance of $\ln A(t)$. |
| $B(t)$ | Sensitivity of a bond with maturity $t$ to the short rate: $(1 - e^{{-a t}})/a$, where $a$ is the mean reversion speed. |
| $\mathbb{{E}}$ | Expected value: the average over infinitely many scenarios. |
| $n$ | Number of scenarios. |

$W$ is the random movement (Brownian motion) that drives each of the three models:

Hull-White: $$dr = (\theta(t) - a \, r) \, dt + \sigma \, dW$$

Vasicek: $$dr = \gamma \, (\mu - r) \, dt + \sigma \, dW$$

Black-Scholes: $$dS = r \, S \, dt + \sigma \, S \, dW$$

Where a formula applies to both Hull-White and Vasicek, $a$ stands for the mean reversion speed, which is $\gamma$ in the Vasicek model.
"""

DECISION = rf"""
Every test compares the scenarios with a value that is known from theory. It looks at many times or maturities, and reports only the largest deviation. There are three kinds of limits:

- **Exact values.** Some values have no random noise. Only a rounding error is allowed, or a fixed tolerance in bps (1 bp = 0.01%).
- **Standard errors.** An average over $n$ scenarios is never exact. Its typical error is the standard error, which is the standard deviation divided by $\sqrt{{n}}$. The deviation is divided by it, and the result must be below {Z_SCORE_MAX}. A correct value exceeds this limit with a probability of about 0.0007%.
- **KS statistic.** This measures the distance between two distributions. The limit of 2.5 is about as rare as {Z_SCORE_MAX} standard errors.

A correct model can still fail now and then, because each test looks at many values. With 100 scenarios, this happens in about 1 of 100 runs. If a test fails, repeat the run with another seed and more scenarios. An error in the model fails again, bad luck does not.

A **warning** means that the noise is so large that the tests can miss errors. **Info** is a result without a limit. **Skipped** means that the input for the test is missing.
"""

NOT_VALIDATED = """
- Whether `a`, `sigma`, `mu` and `gamma` are the right parameters. The tests show that the scenarios follow the chosen parameters, and not that these fit market prices or history.
- Whether the model suits the purpose. For example, Hull-White and Vasicek allow negative rates, and Black-Scholes has a constant volatility.
- Dependence between risk factors. The runs are simulated independently, so there is no link between interest rates and equity.
- Whether the EIOPA files in the folder `data` are for the right date.
"""


# Charts. Each function draws the data that a test stored in its result

def draw_average(axes, x: np.ndarray, average: np.ndarray, standard_error: np.ndarray, expected: float) -> None:
    """The average of the scenarios, its expected value and a band of 3 standard errors."""
    axes.fill_between(x, expected - 3 * standard_error, expected + 3 * standard_error, color=GREY, alpha=0.18, linewidth=0, label="3 standard errors")
    axes.plot(x, average, color=BLUE, linewidth=2, label="Average of the scenarios")
    axes.axhline(expected, color=INK, linewidth=1, linestyle="--", label="Expected value")


def draw_published_curve(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Maturity (years)", "Spot rate")
    axes.plot(data["maturities"], data["published"], color=BLUE, linewidth=5, alpha=0.4, label="Published by EIOPA")
    axes.plot(data["maturities"], data["spot_rates"], color=BLUE, linewidth=1.5, label="Generator")
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    return figure


def draw_vasicek_curve(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Maturity (years)", "Spot rate")
    years = data["selected"][::2]
    axes.plot(data["time"], data["model"], color=INK, linewidth=1.5, label="Vasicek formula (expected)")
    axes.plot(data["time"][years], data["scenarios"][years], color=BLUE, linestyle="none", marker="o", markersize=5, label="Vasicek scenarios")
    axes.plot(data["time"], data["input"], color=GREY, linewidth=1, linestyle=":", label="Input curve (not a target)")
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    return figure


def draw_correlation(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Lag (time steps)", "Correlation")
    axes.bar(data["lags"], data["correlation"], width=0.6, color=BLUE, label="Scenarios")
    limit = Z_SCORE_MAX * data["standard_error"]
    axes.plot(data["lags"], limit, color=INK, linewidth=1, linestyle="--", label="Limit")
    axes.plot(data["lags"], -limit, color=INK, linewidth=1, linestyle="--")
    return figure


def draw_log_variance(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Year", "Standard errors")
    axes.plot(data["time"], data["z_scores"], color=BLUE, linewidth=2, label="Deviation")
    axes.axhline(Z_SCORE_MAX, color=INK, linewidth=1, linestyle="--", label="Limit")
    axes.set_ylim(bottom=0)
    return figure


def draw_log_distribution(name: str, data: dict) -> Figure:
    figure, axes = new_chart(f"{name}, year {data['year']:.4g}", "Standard deviations from the mean", "Density")
    edges, width = data["edges"], data["edges"][1] - data["edges"][0]
    axes.bar(edges[:-1], data["counts"] / max(data["counts"].sum(), 1) / width, width=0.9 * width, align="edge", color=BLUE, alpha=0.6, label="Scenarios")
    grid = np.linspace(edges[0], edges[-1], 200)
    axes.plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), color=INK, linewidth=1.5, label="Normal distribution")
    return figure


def draw_percentiles(name: str, data: dict) -> Figure:
    quantity = "Equity index" if data["is_equity"] else "Short rate"
    figure, axes = new_chart(name, "Year", quantity)
    axes.fill_between(data["time"], data["simulated"][0], data["simulated"][4], color=BLUE, alpha=0.18, linewidth=0, label="Scenarios, 5% to 95%")
    axes.fill_between(data["time"], data["simulated"][1], data["simulated"][3], color=BLUE, alpha=0.3, linewidth=0, label="Scenarios, 25% to 75%")
    for i, line in enumerate(data["expected"]):
        axes.plot(data["time"], line, color=INK, linewidth=1, linestyle="--", label="Formula, 5%, 50%, 95%" if i == 0 else None)
    if data["is_equity"]:
        axes.set_yscale("log")
    else:
        axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    return figure


def draw_martingale(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Year", "Average of A(t)")
    draw_average(axes, data["time"], data["average"], data["standard_error"], 1)
    return figure


def draw_buy_and_hold(name: str, data: dict) -> Figure:
    strategy = data["strategies"][-1] # The longest maturity has the most noise
    figure, axes = new_chart(f"{name}, {strategy['label']}", "Year", "Discounted value of 1")
    draw_average(axes, strategy["time"], strategy["average"], strategy["standard_error"], 1)
    return figure


def draw_forward_return(name: str, data: dict) -> Figure:
    strategy = data["strategies"][-1]
    figure, axes = new_chart(f"{name}, {strategy['label']}", "Start (year)", "Discounted profit (bps)")
    draw_average(axes, strategy["time"], strategy["average"] * 1e4, strategy["standard_error"] * 1e4, 0)
    return figure


def draw_number_of_scenarios(name: str, data: dict) -> Figure:
    figure, axes = new_chart(f"{name}, year {data['year']:.4g}", "Number of scenarios", "Average of A(t)")
    draw_average(axes, data["counts"], data["average"], data["standard_error"], 1)
    return figure


def draw_put_options(name: str, data: dict) -> Figure:
    figure, axes = new_chart(name, "Expiry (years)", f"Volatility of the {'index' if data['is_equity'] else '10 year bond'}")
    axes.plot(data["expiry"], data["implied"], color=BLUE, linewidth=2, marker="o", markersize=4, label="Implied by the scenarios")
    axes.plot(data["expiry"], data["expected"], color=INK, linewidth=1, linestyle="--", label="Formula")
    axes.set_ylim(0, 1.3 * max(np.max(data["expected"]), np.max(data["implied"])))
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    return figure


# Name of the test: function that draws its chart, and what the chart shows
CHARTS = {
    "Published EIOPA curve": (draw_published_curve, "The two curves must lie on top of each other."),
    "Vasicek has its own curve": (draw_vasicek_curve, "The dots must lie on the solid line: the scenarios then follow the Vasicek formula. The gap to the dotted line comes from the parameters and is not an error."),
    "Independence over time": (draw_correlation, "All bars must stay between the dashed lines."),
    "Variance of the logarithm": (draw_log_variance, "The deviation at every time step must stay below the dashed line."),
    "Normal distribution of the logarithm": (draw_log_distribution, "The bars must follow the line."),
    "Percentiles": (draw_percentiles, "The dashed lines must follow the edges of the light area and the middle of the dark area."),
    "Martingale test": (draw_martingale, "The average must stay close to 1. It normally stays inside the grey band."),
    "Buy-and-hold strategy": (draw_buy_and_hold, "The strategy that starts today. The average must stay close to 1."),
    "Forward return strategy": (draw_forward_return, "The average profit must stay close to 0."),
    "Enough scenarios": (draw_number_of_scenarios, "The average at the end of the run settles as more scenarios are used."),
    "Put options": (draw_put_options, "The volatility that follows from the option prices at the money must match the formula."),
}


# Report

def write_result(results: dict) -> str:
    """The result of one test: a table with a row for each run, then the charts and tables."""
    rows = []
    for name, result in results.items():
        has_limit = np.isfinite(result.limit)
        value = "–" if result.status == "SKIPPED" else f"{result.value:.3g}"
        rows.append([name, value, f"{result.limit:g}" if has_limit else "none", result.unit, result.location, write_status(result.status)])
    value_name = "Largest deviation" if any(np.isfinite(result.limit) for result in results.values()) else "Largest difference"
    parts = [write_table(["Run", value_name, "Limit", "Unit", "Where", "Result"], rows)]

    title = next(iter(results.values())).name
    charts = [write_chart(CHARTS[title][0](name, result.chart), f"{title}, {name}") for name, result in results.items() if result.chart]
    if charts:
        parts.append(f'<p class="small">{CHARTS[title][1]}</p><div class="charts">{"".join(charts)}</div>')
    for name, result in results.items():
        if result.table is not None:
            table = result.table
            parts.append(f'<details><summary class="small">Table for {html.escape(name)}</summary>'
                         + write_table([table.index.name] + list(table.columns), [[index] + list(row) for index, row in zip(table.index, table.to_numpy())]) + "</details>")
    return "".join(parts)


def write_section(number: str, section: dict, results: dict) -> str:
    """One test as a section of a textbook."""
    return (f'<section id="test-{number}"><h3>{number} {html.escape(section["name"])}</h3>'
            f'<div class="label">Background</div>{write_text(section["background"])}'
            f'<div class="label">Test</div>{write_text(section["test"])}'
            f'<div class="label">Result</div>{write_result(results)}</section>')


def write_differences(results_per_run: dict) -> str:
    """The martingale tests in basis points, with the fixed limits of the repository Validation_Economic_Stochastic_Generator."""
    rows = [[name] + criteria for name, results in results_per_run.items() for result in results for criteria in result.criteria]
    if not rows:
        return ""
    return ('<section><h3>Differences in basis points</h3><p>The same strategies, measured in bps of the invested amount instead of standard errors. The limits come from the repository '
            'Validation_Economic_Stochastic_Generator. They do not depend on the number of scenarios, so a correct model can exceed them because of noise. They are shown for comparison and do not change the result of the report.</p>'
            + write_table(["Run", "Strategy", "Mean", "Limit", "Largest", "Limit", "Met"], rows) + "</section>")


def build_report(parameters: pd.DataFrame, results_per_run: dict, output_file: str) -> str:
    """
    Builds the HTML page of the report.

    Args:
        parameters (DataFrame): content of Parameters.csv, with the seeds that were used.
        results_per_run (dict): name of the run and its list of TestResult. "All runs" has the tests of the whole output.
        output_file (str): path of the scenario file.
    """
    # The chapters, with the tests that have a result
    overview, chapters = [], []
    links = {}
    run_names = [name for name in results_per_run if name != "All runs"]
    for tests in CHAPTERS.items():
        sections = []
        for section in map(read_section, tests[1]):
            results = {name: result for name, run_results in results_per_run.items() for result in run_results if result.name == section["name"]}
            if results:
                sections.append((f"{len(chapters) + 1}.{len(sections) + 1}", section, results))
        if not sections:
            continue
        overview.append(f'<tr class="chapter"><td colspan="{len(run_names) + 1}">{len(chapters) + 1} {tests[0]}</td></tr>')
        for number, section, results in sections:
            links[section["name"]] = f'<a href="#test-{number}">{number} {html.escape(section["name"])}</a>'
            if "All runs" in results:
                cells = f'<td colspan="{len(run_names)}">{write_status(results["All runs"].status)}</td>'
            else:
                cells = "".join(f"<td>{write_status(results[name].status) if name in results else '–'}</td>" for name in run_names)
            overview.append(f"<tr><td>{links[section['name']]}</td>{cells}</tr>")
        content = "".join(write_section(*section) for section in sections)
        if tests[0] == "Martingale":
            content += write_differences(results_per_run)
        chapters.append(f"<h2>{len(chapters) + 1} {tests[0]}</h2>{content}")

    all_results = [(name, result) for name, results in results_per_run.items() for result in results]
    count = {status: sum(result.status == status for _, result in all_results) for status in STATUS_SYMBOLS}
    verdict = "FAIL" if count["FAIL"] else "WARNING" if count["WARNING"] else "PASS"
    verdict_text = {"FAIL": "At least one test failed. Do not use the scenarios before the cause is known.",
                    "WARNING": "No test failed, but the noise is too large for a reliable validation. Use more scenarios.",
                    "PASS": "All tests passed."}[verdict]
    skipped = f', {count["SKIPPED"]} skipped' if count["SKIPPED"] else ""
    problems = [[name, links[result.name], result.location, write_status(result.status)] for name, result in all_results if result.status in ["FAIL", "WARNING"]]
    # The random deviations closest to their limit show where a run was unlucky, even if all tests passed
    closest = sorted([item for item in all_results if item[1].unit in ["standard errors", "KS statistic"]], key=lambda item: -item[1].value / item[1].limit)[:5]
    inputs = parameters.reset_index()
    versions = f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, matplotlib {matplotlib.__version__}"

    parts = [f'<h1>Validation report</h1><p class="small">Light Economic Generator, {datetime.now():%d %B %Y, %H:%M}</p>',
             f'<p class="verdict {verdict}"><b>{STATUS_SYMBOLS[verdict]} {verdict}</b>: {verdict_text} {count["PASS"]} passed, {count["FAIL"]} failed, {count["WARNING"]} warnings{skipped}.</p>']
    if problems:
        parts.append("<section><h3>Tests that need attention</h3>" + write_table(["Run", "Test", "Where", "Result"], problems) + "</section>")
    parts += ['<section><h3>Overview</h3><p>Each test has its own section with the background, the test and the result. Click on a test to go there.</p>',
              f'<div class="scroll"><table class="overview"><tr><th>Test</th>{"".join(f"<th>{html.escape(name)}</th>" for name in run_names)}</tr>{"".join(overview)}</table></div></section>',
              f"<h2>Before you start</h2><section><h3>Symbols and models</h3>{write_text(BASICS)}</section>",
              f"<section><h3>How a test is decided</h3>{write_text(DECISION)}</section>",
              *chapters,
              f"<h2>Appendix</h2><section><h3>What is not validated</h3>{write_text(NOT_VALIDATED)}</section>"]
    if closest:
        parts.append("<section><h3>Largest random deviations</h3><p>The five results closest to their limit. They show where a run was unlucky, even if all tests passed.</p>"
                     + write_table(["Run", "Test", "Where", "Deviation", "Limit", "Unit"], [[name, links[result.name], result.location, f"{result.value:.3g}", f"{result.limit:g}", result.unit] for name, result in closest]) + "</section>")
    parts.append("<section><h3>Input</h3>" + write_table(["Parameter"] + run_names, [[column] + ["" if pd.isna(value) else str(value) for value in inputs[column]] for column in inputs.columns])
                 + f'<p class="small">Scenario file: {html.escape(output_file)}<br>{versions}</p></section>')
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Validation report</title><style>{STYLE}</style></head><body>{"".join(parts)}</body></html>'


def write_validation_report(parameters: pd.DataFrame, model_inputs: list, scenarios: pd.DataFrame, output_file: str, report_file: str) -> bool:
    """
    Validates all runs and writes the report as a single HTML file.

    Args:
        parameters (DataFrame): content of Parameters.csv.
        model_inputs (list): [modeling_parameters, curve_parameters] of every run, with a seed.
        scenarios (DataFrame): scenarios of all runs, as written to the output file.
        output_file (str): path of the scenario file.
        report_file (str): path of the report.

    Returns:
        bool: True if no test failed.
    """
    parameters = parameters.assign(seed=[modeling_parameters["seed"] for modeling_parameters, _ in model_inputs])
    validations = []
    start = 0
    for run_id, [modeling_parameters, curve_parameters] in zip(parameters.index, model_inputs):
        print(f"Validating run {run_id} ...")
        end = start + modeling_parameters["num_paths"]
        validations.append(validate_run(run_id, parameters.loc[run_id], modeling_parameters, curve_parameters, scenarios.iloc[start:end]))
        start = end

    print("Checking the output file ...")
    results_per_run = {validation["name"]: validation["results"] for validation in validations}
    results_per_run["All runs"] = validate_all_runs(validations, output_file, scenarios)

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(build_report(parameters, results_per_run, output_file))

    results: list[TestResult] = [result for results in results_per_run.values() for result in results]
    failed = sum(result.status == "FAIL" for result in results)
    warned = sum(result.status == "WARNING" for result in results)
    print(f"Validation: {len(results)} results, {failed} failed, {warned} warnings. The report is in {report_file}")
    return failed == 0
