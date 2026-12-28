"""
Tools for the validation report: limits, investment strategies, statistics and the preparation of a run.
The tests themselves are in validation_tests.py, and the closed formulas in closed_formulas.py.
"""
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import pandas as pd
from numpy import ndarray
from closed_formulas import build_rate_model, calculate_log_bond_price, normal_cdf
from term_structure import calculate_zero_coupon_price
from black_scholes import calculate_black_scholes_paths
from vasicek import calculate_vasicek_paths
from hull_white import calculate_hull_white_paths

# Limits of the tests
Z_SCORE_MAX = 4.5             # Monte Carlo estimates: largest allowed deviation in standard errors
KS_MAX = 2.5                  # Kolmogorov-Smirnov statistic. As rare as a z-score of 4.5
NUMERICAL_PRECISION = 1e-8    # Quantities that are exact, up to rounding errors
SPOT_RATE_MAX_BPS = 0.1       # Spot rates against the published curve. EIOPA publishes them to 0.1 bps
UFR_GAP_MAX_BPS = 1.01        # EIOPA sets alpha so that this gap is at most 1 bp (0.01 for its rounding)
FORWARD_RATE_MAX_BPS = 1.0    # Error of the finite difference approximation of the forward rate
FORWARD_RATE_STEP = 0.01      # Step size for the forward rate in the test of the ultimate forward rate
STANDARD_ERROR_MAX = 0.10     # Above this relative standard error, the martingale test shows very little

MINIMUM_PATHS = 100           # Below this number of scenarios, the statistical tests are not meaningful

PERCENTILES = np.array([0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995])
BOND_TENORS = [1, 5, 10, 20]  # Remaining maturity of the bonds that are priced, in years
STRATEGY_TERMS = [1, 2, 3, 4, 5]  # Maturity of the bonds in the investment strategies, in years
OPTION_TENOR = 10             # Remaining maturity of the bond under the bond options, in years


# Result of a test

@dataclass
class TestResult:
    """Result of one test: the largest deviation found, its limit and where it was found."""
    __test__ = False # Not a pytest test class

    value: float
    limit: float
    unit: str
    location: str
    status: str                                   # PASS, FAIL, WARNING, INFO or SKIPPED
    name: str = ""                                # Title of the test
    chart: dict = field(default_factory=dict)     # Data for the chart of the test
    table: pd.DataFrame | None = None             # Table shown below the result
    criteria: list = field(default_factory=list)  # Rows for the table of differences in bps


def compare(deviations: ndarray, limit: float, unit: str, locations=None, **details) -> TestResult:
    """
    Compares the largest absolute deviation with its limit. The test fails if any deviation
    is not a number, so that a calculation error cannot pass unnoticed.

    Args:
        deviations (ndarray): deviations from the expected values.
        limit (float): the test passes if all absolute deviations are below the limit.
        locations (list): description of each deviation (Ex. "t = 10"), to show where the largest one is.
        details: chart, table and criteria of the TestResult.
    """
    deviations = np.abs(np.atleast_1d(deviations).astype(float)).ravel()
    largest = int(np.argmax(np.where(np.isnan(deviations), np.inf, deviations)))
    value = deviations[largest]
    status = "PASS" if value < limit else "FAIL"
    return TestResult(value, limit, unit, "" if locations is None else locations[largest], status, **details)


def at_times(time: ndarray) -> list:
    return [f"t = {t:.4g}" for t in time]


def select_time_steps(time: ndarray) -> ndarray:
    """Positions of the time steps used for tables and slower tests: a few whole years and the end of the run."""
    years = [year for year in [1, 5, 10, 20, 30, 40, 50, 75, 100] if year < time[-1]] + [time[-1]]
    positions = np.round(np.array(years) / time[1]).astype(int)
    return np.unique(np.clip(positions, 1, len(time) - 1))


def select_strategy_terms(time: ndarray) -> list:
    """Maturities of the investment strategies as (years, time steps), rounded to the time grid of the run."""
    num_steps = np.unique(np.round(np.array(STRATEGY_TERMS) / time[1]).astype(int))
    return [(n * time[1], int(n)) for n in num_steps if 1 <= n < len(time)]


# Investment strategies

def calculate_log_bond_growth(model: dict, time: ndarray, short_rate: ndarray, log_discount: ndarray, num_steps: int) -> ndarray:
    """
    Logarithm of G(S,T) = D(T) / (D(S) P(S,T)) for every start S on the time grid, where T is num_steps
    time steps after S. This is the discounted payoff of investing 1 at time S in zero-coupon bonds that
    mature at T. ln G is normal with mean -V(T-S)/2 and variance V(T-S), and independent of the past.

    Returns:
        ndarray: shape (num_paths, number of starts). Column i starts at time[i].
    """
    log_bond_price = calculate_log_bond_price(model, time[:-num_steps], num_steps * time[1], short_rate[:, :-num_steps])
    return log_discount[:, num_steps:] - log_discount[:, :-num_steps] - log_bond_price


def roll_bonds(log_growth: ndarray, num_steps: int) -> ndarray:
    """
    Logarithm of the discounted value of a buy-and-hold strategy: at maturity, the whole payoff buys new
    bonds of the same maturity. The value after several bonds is the product of their growths G.

    Args:
        log_growth (ndarray): result of calculate_log_bond_growth.
        num_steps (int): maturity of the bonds in time steps.

    Returns:
        ndarray: same shape as log_growth. Column i is the value when the bond bought at time[i] matures. The
            strategy started at time[i % num_steps], so every start within the first maturity is covered.
    """
    log_value = log_growth.copy()
    for i in range(num_steps, log_value.shape[1]):
        log_value[:, i] += log_value[:, i - num_steps]
    return log_value


# Statistics

def calculate_mean_z_score(samples: ndarray, expected: ndarray, standard_deviation: ndarray) -> ndarray:
    """z = (average - expected) / (standard deviation / sqrt(n)), for every column of samples."""
    return (np.mean(samples, axis=0) - expected) / (standard_deviation / np.sqrt(len(samples)))


def calculate_variance_z_score(samples: ndarray, expected: ndarray) -> ndarray:
    """The sample variance of n normal variables has a relative standard error of sqrt(2/(n-1))."""
    return (np.var(samples, axis=0, ddof=1) / expected - 1) / np.sqrt(2 / (len(samples) - 1))


def calculate_covariance_z_score(x: ndarray, y: ndarray, expected: ndarray, variance_x: ndarray, variance_y: ndarray) -> ndarray:
    """The sample covariance of n normal pairs has the variance (Var[x] Var[y] + Cov[x,y]^2) / n."""
    covariance = np.mean((x - np.mean(x, axis=0)) * (y - np.mean(y, axis=0)), axis=0)
    return (covariance - expected) / np.sqrt((variance_x * variance_y + expected**2) / len(x))


def calculate_ks_statistic(samples: ndarray) -> float:
    """
    Kolmogorov-Smirnov statistic sqrt(n) max |F_n(x) - N(x)|, the largest distance between the
    distribution of the samples and the standard normal distribution. Values above 2.5 have a
    probability of about 2 exp(-2 * 2.5^2) = 0.0007%.
    """
    samples = np.sort(samples, axis=None)
    n = len(samples)
    # Interpolated on a fine grid. The interpolation error is below 1e-7
    grid = np.linspace(-9, 9, 20001)
    probability = np.interp(samples, grid, normal_cdf(grid))
    position = np.arange(n)
    return np.sqrt(n) * max(np.max((position + 1) / n - probability), np.max(probability - position / n))


# Simulation

def simulate(modeling_parameters: dict, zero_coupon_price: callable) -> dict:
    """Simulates the paths of one run with the same functions and the same seed as the generator."""
    p = modeling_parameters
    if p["run_type"] == "HW":
        return calculate_hull_white_paths(p["num_paths"], p["num_steps"], p["end_time"], zero_coupon_price,
                                          p["a"], p["sigma"], p["tolerance"], p["seed"])
    if p["run_type"] == "BS":
        return calculate_black_scholes_paths(p["num_paths"], p["num_steps"], p["end_time"], zero_coupon_price,
                                             p["sigma"], p["seed"])
    return calculate_vasicek_paths(p["num_paths"], p["num_steps"], p["end_time"], zero_coupon_price,
                                   p["mu"], p["sigma"], p["gamma"], p["tolerance"], p["seed"])

# Preparation of a run

@dataclass
class Run:
    """
    Everything the tests need to know about one row of Parameters.csv. The arrays of the scenarios have
    the shape (number of scenarios, number of time steps + 1), and the first column is time 0.
    """
    name: str                     # Ex. "HW-11"
    parameters: dict              # Model parameters
    row: pd.Series                # Row of Parameters.csv
    curve_parameters: dict        # Smith-Wilson calibration
    table: pd.DataFrame           # Scenarios as written to the output file
    zero_coupon_price: Callable   # Price P(0,t) of the input curve
    paths: dict                   # Second simulation with the same seed
    paths_without_volatility: dict
    model: dict | None            # Closed-form solution of the rate model. None for Black-Scholes
    model_without_volatility: dict | None

    time: ndarray                 # Time grid
    dt: float                     # Length of a time step
    selected: ndarray             # Positions of the time steps used for tables and slower tests
    expiry_steps: ndarray         # Positions of the whole years, used as expiries of options

    # Only calculated if sigma > 0
    bond_price: ndarray | None = None          # Expected discount factor P(0,t) of the model
    log_asset: ndarray | None = None           # ln A(t), where A(t) is the discounted asset with the average 1
    log_variance: Callable | None = None       # Closed-form variance V(t) of ln A(t)
    noise: ndarray | None = None               # Recovered random numbers, one column per time step

    @property
    def is_equity(self) -> bool:
        return self.parameters["run_type"] == "BS"

    @property
    def sigma(self) -> float:
        return self.parameters["sigma"]

    @property
    def num_paths(self) -> int:
        return self.parameters["num_paths"]


def prepare_run(run_id, row: pd.Series, modeling_parameters: dict, curve_parameters: dict, table: pd.DataFrame) -> Run:
    """
    Repeats the simulation of a run and calculates the quantities that several tests share.

    The scenario table only contains the index or the discount factor. The other quantities, such as the
    short rate, come from a second simulation with the same seed. The test "Reproduced from the seed"
    checks that it is equal to the table, so all results apply to the written scenarios.
    """
    p = modeling_parameters
    zero_coupon_price = lambda t: calculate_zero_coupon_price(t, curve_parameters["target_maturities"], curve_parameters["calibration_vector"],
                                                              curve_parameters["ultimate_forward_rate"], curve_parameters["convergence_speed"])
    without_volatility = {**p, "sigma": 0.0, "num_paths": 2}
    is_equity = p["run_type"] == "BS"
    paths = simulate(p, zero_coupon_price)
    time, dt = paths["time"], paths["time"][1]
    # Expiries of the options: every whole year, or only the end of a run shorter than a year
    years = np.arange(1, int(time[-1]) + 1) if time[-1] >= 1 else np.array([time[-1]])

    run = Run(name=f"{p['run_type']}-{run_id}", parameters=p, row=row, curve_parameters=curve_parameters, table=table,
              zero_coupon_price=zero_coupon_price, paths=paths, paths_without_volatility=simulate(without_volatility, zero_coupon_price),
              model=None if is_equity else build_rate_model(p, zero_coupon_price),
              model_without_volatility=None if is_equity else build_rate_model(without_volatility, zero_coupon_price),
              time=time, dt=dt, selected=select_time_steps(time),
              expiry_steps=np.unique(np.clip(np.round(years / dt).astype(int), 1, len(time) - 1)))
    if run.sigma == 0:
        return run

    if is_equity:
        # A(t) = P(0,t) S(t)
        run.bond_price = zero_coupon_price(time)
        run.log_asset = np.log(paths["S"] * run.bond_price)
        run.log_variance = lambda t: run.sigma**2 * t
        run.noise = (np.diff(run.log_asset, axis=1) + run.sigma**2 * dt / 2) / (run.sigma * np.sqrt(dt))
    else:
        # A(t) = D(t) / P(0,t). The noise is what remains of r(t+dt) after the mean reversion of r(t)
        run.bond_price = run.model["price"](time)
        run.log_asset = np.log(paths["M"]) - np.log(run.bond_price)
        run.log_variance = run.model["integral_variance"]
        x = paths["R"] - run.model["mean"](time)
        run.noise = (x[:, 1:] - np.exp(-run.model["a"] * dt) * x[:, :-1]) / np.sqrt(run.model["variance"](dt))
    return run
