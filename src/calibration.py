"""
Estimates the Hull-White parameters a and sigma from past EIOPA curves.

The calculations are in this file, the report in calibration_report.py, and the command that runs both in calibrate.py.
"""
import os
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd
from numpy import ndarray
import read_input
from closed_formulas import calculate_duration
from validation_tools import SPOT_RATE_MAX_BPS

HISTORY_FILE = "Curves_history_no_VA.csv"

MEAN_REVERSION_GRID = np.arange(1, 1001) / 1000   # Values of a that are tried: 0.001, 0.002, ..., 1
MINIMUM_MATURITY = 5      # Shorter rates follow the central bank and do not fit the shape of the model
MINIMUM_MONTHS = 12       # With fewer monthly changes, there is no estimate
FEW_MONTHS = 36           # With fewer monthly changes, there is a warning
JUMP_LIMIT = 7            # A monthly change above this number of (robust) standard deviations gives a warning
NUM_RESAMPLES = 1000      # Repetitions used to measure how certain the estimate is
PERIODS = [3, 5, 10]      # Lengths of the history that are compared, in years


@dataclass
class Calibration:
    """Result of the calibration of one Hull-White run."""
    name: str                       # Ex. "HW-11"
    country: str
    dates: pd.PeriodIndex           # Months of the changes that were used
    a: float
    sigma: float
    a_is_fixed: bool                # True if the user supplied a
    maturities: ndarray             # Maturities used for the fit
    observed: ndarray               # Observed yearly volatility of the spot rates
    fitted: ndarray                 # Volatility that follows from a and sigma
    errors: ndarray                 # Typical error of the fit for every value of MEAN_REVERSION_GRID
    a_range: ndarray                # 5% and 95% percentile of a when the months are drawn again
    sigma_range: ndarray            # The same for sigma
    periods: list                   # Rows (period, a, sigma) for several lengths of the history
    warnings: list = field(default_factory=list)


# Data

def read_curve_history(country: str) -> pd.DataFrame:
    """
    Reads the past EIOPA spot rates of one country.

    Returns:
        DataFrame: spot rates as decimals, with one row per month and one column per maturity in years.
    """
    path = os.path.join(read_input.DATA_FOLDER, HISTORY_FILE)
    if not os.path.isfile(path):
        raise ValueError(f"The file {HISTORY_FILE} was not found in the folder data")
    history = pd.read_csv(path)
    history = history[history["Country"] == country]
    if history.empty:
        raise ValueError(f"Country {country!r} is not in {HISTORY_FILE}")
    history.index = pd.PeriodIndex(history["Date"], freq="M", name="Month")
    history = history.drop(columns=["Date", "Country"]).astype(float).sort_index()
    history.columns = history.columns.astype(int)
    if history.index.has_duplicates:
        raise ValueError(f"{HISTORY_FILE} has more than one curve for {country} in {history.index[history.index.duplicated()][0]}")
    if history.isna().any(axis=None):
        raise ValueError(f"{HISTORY_FILE} has blank rates for {country}")
    return history


def find_curve_month(history: pd.DataFrame, spot_rates: pd.Series) -> pd.Period | None:
    """
    The curve files do not contain their date. This function finds the month in which EIOPA published
    the curve of the run, by comparing its spot rates with the history. None if there is no such month.
    The spot rates of the run may be calculated from the parameter file, and EIOPA rounds the published ones to 0.1 bps.
    """
    maturities = [maturity for maturity in history.columns if maturity in spot_rates.index]
    difference = np.abs(history[maturities] - spot_rates[maturities].astype(float).to_numpy()).max(axis=1)
    matches = history.index[difference * 1e4 < SPOT_RATE_MAX_BPS]
    return matches[-1] if len(matches) > 0 else None


def calculate_monthly_changes(history: pd.DataFrame) -> pd.DataFrame:
    """Monthly changes of the continuously compounded spot rates. Changes over a missing month are left out."""
    changes = np.log1p(history).diff()
    is_next_month = np.diff(history.index.asi8, prepend=history.index.asi8[0]) == 1
    return changes[is_next_month]


def find_jump(changes: pd.DataFrame) -> pd.Period | None:
    """
    Month with a change that is far larger than all others, Ex. because the country changed its currency.
    The size is measured with the median absolute deviation, which the jump itself does not influence.
    """
    distance = np.abs(changes - changes.median())
    spread = 1.4826 * distance.median() # Equal to the standard deviation for a normal distribution
    size = (distance / spread).max(axis=1)
    return size.idxmax() if size.max() > JUMP_LIMIT else None


# Fit

def calculate_spot_rate_volatility(a, sigma: float, maturities: ndarray) -> ndarray:
    """
    Yearly volatility of the spot rates in the Hull-White model.

    A bond with the remaining maturity tau has the price exp(A - B(tau) r), where B(tau) = (1-exp(-a tau))/a
    and A does not depend on the short rate r. Its spot rate is therefore (B(tau) r - A)/tau, so a movement of the
    short rate with volatility sigma moves the spot rate with volatility sigma B(tau)/tau.
    """
    return sigma * calculate_duration(a, maturities) / maturities


def fit_hull_white(observed: ndarray, maturities: ndarray, mean_reversion_rates: ndarray) -> tuple:
    """
    Finds the a and sigma whose spot rate volatilities are closest to the observed ones (least squares).

    The model volatility is sigma times m(a), with m(a) = B(tau)/tau. For a given a, the best sigma is
    therefore known in closed form, and only a has to be searched:

        sigma(a) = sum of m(a) observed / sum of m(a)^2

    Args:
        observed (ndarray): observed volatilities, one per maturity in the last dimension. More
            dimensions are allowed, and every set of volatilities then gets its own fit.
        maturities (ndarray): maturities in years.
        mean_reversion_rates (ndarray): values of a that are tried.

    Returns:
        tuple: a, sigma, and the typical error (root mean square) for every a that was tried.
    """
    shape = calculate_spot_rate_volatility(mean_reversion_rates[:, np.newaxis], 1.0, maturities)
    sigma = observed @ shape.T / np.sum(shape**2, axis=1)
    squared_errors = np.mean((sigma[..., np.newaxis] * shape - observed[..., np.newaxis, :])**2, axis=-1)
    best = np.argmin(squared_errors, axis=-1)
    return mean_reversion_rates[best], np.take_along_axis(sigma, best[..., np.newaxis], axis=-1)[..., 0], np.sqrt(squared_errors)


def calculate_yearly_volatility(changes: ndarray) -> ndarray:
    """Standard deviation of monthly changes (second to last dimension), scaled to one year."""
    return np.std(changes, axis=-2, ddof=1) * np.sqrt(12)


def resample_fit(changes: ndarray, maturities: ndarray, mean_reversion_rates: ndarray) -> tuple:
    """
    Repeats the fit with months that are drawn at random from the history, with replacement (bootstrap).
    The spread of the results shows how much the estimate depends on the months that happened to occur.

    Returns:
        tuple: the 5% and 95% percentiles of a and of sigma.
    """
    rng = np.random.default_rng(1) # Fixed seed, so that the report can be reproduced
    months = rng.integers(len(changes), size=(NUM_RESAMPLES, len(changes)))
    a, sigma, _ = fit_hull_white(calculate_yearly_volatility(changes[months]), maturities, mean_reversion_rates)
    return np.percentile(a, [5, 95]), np.percentile(sigma, [5, 95])


def calibrate_hull_white(name: str, country: str, spot_rates: pd.Series, last_liquid_point: float,
                         years: int = 5, end: str | None = None, fixed_a: float | None = None) -> Calibration:
    """
    Estimates a and sigma of one Hull-White run from the monthly changes of the EIOPA curve.

    Args:
        name (str): name of the run, Ex. "HW-11".
        country (str): country of the run.
        spot_rates (Series): spot rates of the run, indexed by maturity.
        last_liquid_point (float): longest maturity with market data. Longer rates are extrapolated
            towards the ultimate forward rate, so their changes are not used.
        years (int): length of the history.
        end (str): last month of the history, Ex. "2023-03". By default, the month of the curve of the run.
        fixed_a (float): if given, a is not estimated.
    """
    warnings = []
    history = read_curve_history(country)
    curve_month = find_curve_month(history, spot_rates)
    if end is not None:
        try:
            last_month = pd.Period(datetime.strptime(end, "%Y-%m"), freq="M")
        except ValueError:
            raise ValueError(f"The last month must have the form 2023-03, not {end!r}") from None
        if last_month not in history.index:
            raise ValueError(f"{HISTORY_FILE} has no curve for {country} in {last_month}. It covers {history.index[0]} to {history.index[-1]}")
        if curve_month is not None and curve_month != last_month:
            warnings.append(f"The history ends in {last_month}, but the curve of the run is from {curve_month}.")
    elif curve_month is not None:
        last_month = curve_month
    else:
        last_month = history.index[-1]
    if curve_month is None:
        warnings.append(f"The curve of the run is not in {HISTORY_FILE}, so its date is unknown. The history ends in {last_month}. "
                        "Check that this is the date of your curve, and add new curves to the file.")

    maturities = np.array([maturity for maturity in history.columns if MINIMUM_MATURITY <= maturity <= last_liquid_point], dtype=int)
    if len(maturities) == 0 or (len(maturities) == 1 and fixed_a is None):
        raise ValueError(f"{country} has market data for up to {last_liquid_point:g} years, which is too short to estimate a")

    all_changes = calculate_monthly_changes(history.loc[:last_month, maturities])
    def select(number_of_years):
        return all_changes[all_changes.index > last_month - 12 * number_of_years]

    changes = select(years)
    if len(changes) < MINIMUM_MONTHS:
        raise ValueError(f"{HISTORY_FILE} has only {len(changes)} monthly changes for {country} in the chosen period. At least {MINIMUM_MONTHS} are needed")
    if len(changes) < 12 * years:
        warnings.append(f"The history has only {len(changes)} of the {12 * years} monthly changes of the chosen period.")
    if len(changes) < FEW_MONTHS:
        warnings.append(f"Only {len(changes)} monthly changes were used. Use at least {FEW_MONTHS}.")
    jump = find_jump(changes)
    if jump is not None:
        warnings.append(f"The change in {jump} is far larger than all others. Check its cause, for example a change of currency, "
                        "and choose a period without it if it does not belong to normal market movements.")

    grid = MEAN_REVERSION_GRID if fixed_a is None else np.array([fixed_a])
    observed = calculate_yearly_volatility(changes.to_numpy())
    a, sigma, _ = fit_hull_white(observed, maturities, grid)
    if fixed_a is None and a == grid[0]:
        warnings.append(f"The estimate of a is at the lowest value that is tried ({grid[0]:g}). The history shows no mean reversion, "
                        "so the data cannot determine a. Choose a yourself with the option --a.")
    if fixed_a is None and a == grid[-1]:
        warnings.append(f"The estimate of a is at the highest value that is tried ({grid[-1]:g}). Choose a yourself with the option --a.")
    if sigma > 0.1:
        warnings.append("The estimate of sigma is above 0.1, which the generator does not accept.")
    a_range, sigma_range = resample_fit(changes.to_numpy(), maturities, grid)

    # The same fit for other lengths of the history that are fully available, and for the whole history
    selections = {f"{number_of_years} years": select(number_of_years) for number_of_years in sorted({*PERIODS, years})
                  if number_of_years == years or len(select(number_of_years)) == 12 * number_of_years}
    selections[f"All, from {all_changes.index[0]}"] = all_changes
    periods = []
    for period, selected in selections.items():
        period_a, period_sigma, _ = fit_hull_white(calculate_yearly_volatility(selected.to_numpy()), maturities, grid)
        periods.append((period, float(period_a), float(period_sigma)))

    # The error for every a is shown in the report, also if a was chosen by the user
    errors = fit_hull_white(observed, maturities, MEAN_REVERSION_GRID)[2]
    return Calibration(name=name, country=country, dates=changes.index, a=float(a), sigma=float(sigma), a_is_fixed=fixed_a is not None,
                       maturities=maturities, observed=observed, fitted=calculate_spot_rate_volatility(a, sigma, maturities),
                       errors=errors, a_range=a_range, sigma_range=sigma_range, periods=periods, warnings=warnings)
