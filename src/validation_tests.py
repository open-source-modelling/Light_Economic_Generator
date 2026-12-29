"""
The tests of the validation report, in the order in which the report shows them.

Every test is one function. Its docstring is a short section of a textbook: the name of the test, the
mathematical background and the test itself. The report prints this text, so the code and the report
always say the same. Formulas are written in LaTeX between dollar signs.

A test receives a Run (see validation_tools.py) and returns a TestResult, or None if it does not apply
to the model. The notation is explained once, at the start of the report:

    D(t)    discount factor             P(0,t)  expected discount factor, the price of a zero-coupon bond
    r(t)    short rate                  A(t)    discounted asset, which has the average 1
    S(t)    equity index                V(t)    variance of ln A(t)
    n       number of scenarios
"""
import os
import inspect
import numpy as np
import pandas as pd
import read_input
from closed_formulas import calculate_duration, calculate_log_bond_price, calculate_put_price, normal_quantile
from term_structure import calculate_instantaneous_forward_rate, smith_wilson_extrapolate_yield_curve
from validation_tools import *


# Term structure

def check_published_curve(run: Run) -> TestResult:
    r"""
    Published EIOPA curve

    Background
        EIOPA publishes the spot rates, and the parameters of the Smith-Wilson formula behind them. The
        generator only uses the parameters. Its price $P(0,t)$ must lead back to the published spot rate $R(t)$:

        $$P(0,t) = (1 + R(t))^{-t}$$

    Test
        The spot rate is calculated for every published maturity and compared with the file from EIOPA. The
        difference must be below 0.1 bps, because EIOPA rounds the rates to 0.1 bps. Without a file in the column
        `selected_curves_file`, the test is skipped.
    """
    curves_file = run.row.get("selected_curves_file")
    if pd.isna(curves_file):
        return TestResult(np.nan, SPOT_RATE_MAX_BPS, "bps", "no selected_curves_file", "SKIPPED")
    published = pd.read_csv(os.path.join(read_input.DATA_FOLDER, curves_file), index_col=0)[run.row["Country"]]
    maturities, published = published.index.to_numpy(dtype=float), published.to_numpy(dtype=float)
    c = run.curve_parameters
    spot_rates = smith_wilson_extrapolate_yield_curve(maturities, c["target_maturities"], c["calibration_vector"], c["ultimate_forward_rate"], c["convergence_speed"])

    return compare((spot_rates - published) * 1e4, SPOT_RATE_MAX_BPS, "bps", [f"maturity {m:g}" for m in maturities],
                   chart={"maturities": maturities, "published": published, "spot_rates": spot_rates})


def check_price_today(run: Run) -> TestResult:
    r"""
    Price at time 0

    Background
        A payment of 1 that is due today is worth 1:

        $$P(0,0) = 1$$

    Test
        The price is calculated at $t = 0$ and compared with 1.
    """
    return compare(run.zero_coupon_price(0.0) - 1, NUMERICAL_PRECISION, "absolute")


def check_ultimate_forward_rate(run: Run) -> TestResult:
    r"""
    Convergence to the ultimate forward rate

    Background
        Beyond the last liquid point (LLP) there are no reliable market prices. The Smith-Wilson formula lets the
        forward rate $f(0,t)$ move towards the ultimate forward rate (UFR). EIOPA chooses the speed so that the
        gap is at most 1 bp at the convergence point $T_c$, which is the LLP plus the convergence period:

        $$f(0,T_c) \approx \ln(1 + \mathrm{UFR})$$

    Test
        The forward rate at $T_c$ is compared with $\ln(1 + \mathrm{UFR})$. The gap must be at most 1 bp, plus 0.01 bps
        for the rounding of the parameters.
    """
    # The last liquid point and the convergence period are the rows 2 and 3 of the parameter file
    values = pd.read_csv(os.path.join(read_input.DATA_FOLDER, run.row["selected_param_file"]), index_col=0)[run.row["Country"] + "_Values"]
    convergence_point = float(values.iloc[1]) + float(values.iloc[2])
    forward_rate = calculate_instantaneous_forward_rate(convergence_point, run.zero_coupon_price, FORWARD_RATE_STEP)
    ultimate_forward_rate = np.log(1 + run.curve_parameters["ultimate_forward_rate"])

    return compare((forward_rate - ultimate_forward_rate) * 1e4, UFR_GAP_MAX_BPS, "bps", [f"maturity {convergence_point:g}"])


def check_epsilon(run: Run) -> TestResult | None:
    r"""
    Step size epsilon

    Background
        The forward rate is the slope of the logarithm of the price. The generator approximates it with a small
        step, the parameter `epsilon` of the input:

        $$f(0,t) = -\frac{d}{dt} \ln P(0,t)$$

    Test
        The forward rate is calculated again with a step that is 10 times smaller, for maturities up to 100 years.
        If `epsilon` is small enough, the result changes by less than 1 bp.
    """
    if run.is_equity: # Black-Scholes does not use epsilon
        return None
    time = np.linspace(0, 100, 1201)
    epsilon = run.parameters["tolerance"]
    forward_rate = calculate_instantaneous_forward_rate(time, run.zero_coupon_price, epsilon)
    accurate_forward_rate = calculate_instantaneous_forward_rate(time, run.zero_coupon_price, epsilon / 10)

    return compare((forward_rate - accurate_forward_rate) * 1e4, FORWARD_RATE_MAX_BPS, "bps", at_times(time))


def check_vasicek_curve(run: Run) -> TestResult | None:
    r"""
    Vasicek has its own curve

    Background
        Hull-White is fitted to the whole input curve. Vasicek only takes the first rate $r(0)$ from it. After that, its
        curve follows from the parameters $\mu$, $\gamma$ and $\sigma$, and the yield (continuously compounded) moves towards:

        $$R_{\infty} = \mu - \frac{\sigma^2}{2 \gamma^2}$$

        The Vasicek curve and the input curve are therefore different by design. The gap depends on the chosen
        parameters. It is not an error in the simulation.

    Test
        The yield of the Vasicek formula is compared with the yield of the input curve. This is only information, so there is
        no limit. Whether the scenarios follow the Vasicek formula is decided by the martingale test.
    """
    if run.parameters["run_type"] != "V":
        return None
    time = run.time[1:]
    model_price, input_price = run.model["price"](time), run.zero_coupon_price(time)
    average_discount_factor = np.mean(run.paths["M"], axis=0)[1:]
    calculate_yield = lambda price: price**(-1 / time) - 1

    result = compare(-np.log(model_price / input_price) / time * 1e4, np.inf, "bps", at_times(time),
                     chart={"time": time, "model": calculate_yield(model_price), "input": calculate_yield(input_price),
                            "scenarios": calculate_yield(average_discount_factor), "selected": run.expiry_steps - 1})
    result.status = "INFO"
    return result


# Without volatility

def check_scenarios_without_volatility(run: Run) -> TestResult:
    r"""
    Scenarios without volatility

    Background
        With $\sigma = 0$ nothing is random. Every scenario must then be equal to the closed formula, without any
        Monte Carlo noise. This isolates errors in the deterministic part of the model.

        $$D(t) = P(0,t) \quad \mathrm{and} \quad S(t) = \frac{1}{P(0,t)}$$

    Test
        The simulation is repeated with $\sigma = 0$. For Hull-White and Vasicek the discount factor $D(t)$ is compared
        with the formula, and for Black-Scholes the index $S(t)$.
    """
    if run.is_equity:
        ratio = run.paths_without_volatility["S"] * run.zero_coupon_price(run.time)
    else:
        ratio = run.paths_without_volatility["M"] / run.model_without_volatility["price"](run.time)
    return compare(ratio[0] - 1, NUMERICAL_PRECISION, "relative", at_times(run.time))


def check_short_rate_without_volatility(run: Run) -> TestResult | None:
    r"""
    Short rate without volatility

    Background
        Without volatility, the short rate of Hull-White follows the forward rate of the input curve. The short
        rate of Vasicek moves from $r(0)$ to its long-term mean $\mu$:

        Hull-White: $$r(t) = f(0,t)$$

        Vasicek: $$r(t) = \mu + (r(0) - \mu)\, e^{-\gamma t}$$

    Test
        The simulated short rate with $\sigma = 0$ is compared with the formula at every time step.
    """
    if run.is_equity:
        return None
    expected = run.model_without_volatility["mean"](run.time)
    return compare((run.paths_without_volatility["R"] - expected)[0], NUMERICAL_PRECISION, "absolute", at_times(run.time))


def check_rolled_bonds_without_volatility(run: Run) -> TestResult | None:
    r"""
    Reinvested bonds without volatility

    Background
        If nothing is random, all safe investments earn the same. Buying a bond and reinvesting its payoff in the
        next bond must give the return of the discount factor. With maturity dates $T_0, T_1, ..., T_m$:

        $$\frac{1}{P(T_0,T_1)} \cdot \frac{1}{P(T_1,T_2)} \cdots \frac{1}{P(T_{m-1},T_m)} = \frac{D(T_0)}{D(T_m)}$$

    Test
        Both sides are calculated with $\sigma = 0$, for bonds of 1 to 5 years and every start date.
    """
    if run.is_equity:
        return None
    paths = run.paths_without_volatility
    deviations, locations = [], []
    for term, num_steps in select_strategy_terms(run.time):
        log_growth = calculate_log_bond_growth(run.model_without_volatility, run.time, paths["R"], np.log(paths["M"]), num_steps)
        deviations.append(np.expm1(roll_bonds(log_growth, num_steps)[0]))
        locations += [f"{term:.4g} year bonds, t = {t:.4g}" for t in run.time[num_steps:]]
    if not deviations:
        return None
    return compare(np.concatenate(deviations), NUMERICAL_PRECISION, "relative", locations)


# Random numbers

def check_noise_mean(run: Run) -> TestResult:
    r"""
    Mean of the random numbers

    Background
        Every time step of every scenario uses one random number $Z$ from the standard normal distribution, which has
        the mean 0. The generator shifts its random numbers so that their average is exactly 0 at every time step.

        $$\frac{1}{n} \sum_{i=1}^{n} Z_i = 0$$

    Test
        The random numbers are calculated back from the simulated scenarios. Their average must be 0 at every time
        step. Because they come from the scenarios, an error in the simulation is also found.
    """
    return compare(np.mean(run.noise, axis=0), NUMERICAL_PRECISION, "absolute", at_times(run.time[1:]))


def check_noise_variance(run: Run) -> TestResult:
    r"""
    Variance of the random numbers

    Background
        The standard normal distribution has the variance 1. The generator scales its random numbers so that this is
        exact at every time step.

        $$\frac{1}{n} \sum_{i=1}^{n} Z_i^2 = 1$$

    Test
        The variance of the random numbers must be 1 at every time step. This test also finds a wrong volatility or
        a wrong mean reversion speed in the simulation, because the random numbers would then have the wrong size.
    """
    return compare(np.var(run.noise, axis=0) - 1, NUMERICAL_PRECISION, "absolute", at_times(run.time[1:]))


def check_noise_skewness(run: Run) -> TestResult:
    r"""
    Skewness of the random numbers

    Background
        The skewness measures whether large positive values are more common than large negative values. The normal
        distribution is symmetric, so its skewness is 0. For $N$ random numbers, the standard error is $\sqrt{6/N}$.

        $$\mathbb{E}[Z^3] = 0$$

    Test
        The average of $Z^3$ over all random numbers is divided by its standard error.
    """
    return compare(np.mean(run.noise**3) / np.sqrt(6 / run.noise.size), Z_SCORE_MAX, "standard errors")


def check_noise_kurtosis(run: Run) -> TestResult:
    r"""
    Kurtosis of the random numbers

    Background
        The kurtosis measures how common extreme values are. It is 3 for the normal distribution. The scaling to a
        variance of exactly 1 lowers it slightly. For $N$ random numbers, the standard error is $\sqrt{24/N}$.

        $$\mathbb{E}[Z^4] = 3 - \frac{6}{n+1}$$

    Test
        The average of $Z^4$ over all random numbers is compared with this value and divided by its standard error.
    """
    expected = 3 - 6 / (run.num_paths + 1)
    return compare((np.mean(run.noise**4) - expected) / np.sqrt(24 / run.noise.size), Z_SCORE_MAX, "standard errors")


def check_noise_distribution(run: Run) -> TestResult:
    r"""
    Normal distribution of the random numbers

    Background
        The tests above look at single properties. This test looks at the whole distribution. $F_N(x)$ is the share of
        the $N$ random numbers below $x$, and $\Phi(x)$ is the same share for the normal distribution. The
        Kolmogorov-Smirnov (KS) statistic is the largest distance between them:

        $$KS = \sqrt{N} \; \max_x \left| F_N(x) - \Phi(x) \right|$$

    Test
        The KS statistic of all random numbers must be below 2.5.
    """
    return compare(calculate_ks_statistic(run.noise), KS_MAX, "KS statistic")


def check_noise_over_time(run: Run) -> TestResult | None:
    r"""
    Independence over time

    Background
        The future must not depend on the past. The random number of a time step $t$ is therefore not correlated with
        the one $k$ steps later. The standard error is 1 divided by the square root of the number of pairs.

        $$\mathbb{E}[Z_t \, Z_{t+k}] = 0$$

    Test
        The average product is calculated for lags $k$ from 1 to 24 time steps and divided by its standard error.
    """
    num_steps = run.noise.shape[1]
    lags = np.arange(1, min(24, num_steps - 1) + 1)
    if len(lags) == 0:
        return None
    correlation = np.array([np.mean(run.noise[:, lag:] * run.noise[:, :-lag]) for lag in lags])
    standard_error = 1 / np.sqrt(run.num_paths * (num_steps - lags))

    return compare(correlation / standard_error, Z_SCORE_MAX, "standard errors", [f"lag of {lag} steps" for lag in lags],
                   chart={"lags": lags, "correlation": correlation, "standard_error": standard_error})


def check_noise_between_scenarios(run: Run) -> TestResult:
    r"""
    Independence between scenarios

    Background
        Every scenario is a separate random draw. The shift to an average of exactly 0 links the $n$ scenarios
        slightly: if one random number is above 0, the others must be a little below 0 on average.

        $$\mathbb{E}[Z_i \, Z_{i+1}] = -\frac{1}{n-1}$$

    Test
        The average product of neighbouring scenarios is compared with this value and divided by its standard error.
    """
    expected = -1 / (run.num_paths - 1)
    correlation = np.mean(run.noise[1:] * run.noise[:-1])
    standard_error = 1 / np.sqrt((run.num_paths - 1) * run.noise.shape[1])
    return compare((correlation - expected) / standard_error, Z_SCORE_MAX, "standard errors")


def check_independent_runs(noise: dict) -> TestResult | None:
    r"""
    Independence between runs

    Background
        The generator simulates every run on its own. The random numbers $Z$ of one run are therefore not correlated
        with the random numbers $Y$ of another run. Two runs with the same seed break this rule.

        $$\mathbb{E}[Z \, Y] = 0$$

    Test
        The average product is calculated for every pair of runs and divided by its standard error.
    """
    names = list(noise)
    table = pd.DataFrame(np.eye(len(names)), index=pd.Index(names, name="Run"), columns=names)
    z_scores, locations = [], []
    for i, first in enumerate(names):
        for second in names[i+1:]:
            num_paths = min(len(noise[first]), len(noise[second]))
            products = noise[first][:num_paths] * noise[second][:num_paths]
            table.loc[first, second] = table.loc[second, first] = np.mean(products)
            z_scores.append(np.mean(products) * np.sqrt(products.size))
            locations.append(f"{first} and {second}")
    if not z_scores:
        return None
    return compare(z_scores, Z_SCORE_MAX, "standard errors", locations, table=table)


# Distribution

def check_log_mean(run: Run) -> TestResult:
    r"""
    Mean of the logarithm

    Background
        In all three models, the logarithm of the discounted asset $A(t)$ is normally distributed. Its variance is
        $V(t)$. Its mean is just low enough to give $A(t)$ the average 1:

        $$\mathbb{E}[\ln A(t)] = -\frac{V(t)}{2}$$

    Test
        The average of $\ln A(t)$ is compared with $-V(t)/2$ at every time step. There is no noise in this average,
        because the random numbers have the mean 0 exactly.
    """
    deviation = np.mean(run.log_asset, axis=0) + run.log_variance(run.time) / 2
    return compare(deviation[1:], NUMERICAL_PRECISION, "absolute", at_times(run.time[1:]))


def check_log_variance(run: Run) -> TestResult:
    r"""
    Variance of the logarithm

    Background
        For Black-Scholes, the variance of the logarithm grows evenly over time. For Hull-White and Vasicek, it comes
        from the integral of the short rate, where $a$ is the mean reversion speed ($\gamma$ for Vasicek):

        Black-Scholes: $$V(t) = \sigma^2 t$$

        Hull-White and Vasicek: $$V(t) = \sigma^2 \int_0^t B(u)^2 du, \quad B(u) = \frac{1 - e^{-a u}}{a}$$

    Test
        The variance of $\ln A(t)$ over all scenarios is divided by $V(t)$ at every time step. The ratio must be 1, and
        its standard error is $\sqrt{2/(n-1)}$. The integral is calculated numerically, independent of the generator.
    """
    z_scores = calculate_variance_z_score(run.log_asset[:, 1:], run.log_variance(run.time[1:]))
    return compare(z_scores, Z_SCORE_MAX, "standard errors", at_times(run.time[1:]), chart={"time": run.time[1:], "z_scores": np.abs(z_scores)})


def check_log_distribution(run: Run) -> TestResult:
    r"""
    Normal distribution of the logarithm

    Background
        Subtracting the mean and dividing by the standard deviation turns $\ln A(t)$ into a standard normal variable:

        $$\frac{\ln A(t) + V(t)/2}{\sqrt{V(t)}} \sim N(0,1)$$

    Test
        The KS statistic of this variable is calculated at a few selected times. It must be below 2.5.
    """
    variance = run.log_variance(run.time)
    standardised = (run.log_asset[:, run.selected] + variance[run.selected] / 2) / np.sqrt(variance[run.selected])
    statistics = [calculate_ks_statistic(column) for column in standardised.T]

    edges = np.linspace(-4.5, 4.5, 37)
    return compare(statistics, KS_MAX, "KS statistic", at_times(run.time[run.selected]),
                   chart={"year": run.time[-1], "edges": edges, "counts": np.histogram(standardised[:, -1], bins=edges)[0]})


def check_short_rate_mean(run: Run) -> TestResult | None:
    r"""
    Mean of the short rate

    Background
        The average short rate of Hull-White is the forward rate plus a small convexity term. For Vasicek it moves
        from $r(0)$ to the long-term mean $\mu$:

        Hull-White: $$\mathbb{E}[r(t)] = f(0,t) + \frac{\sigma^2}{2} B(t)^2$$

        Vasicek: $$\mathbb{E}[r(t)] = \mu + (r(0) - \mu)\, e^{-\gamma t}$$

    Test
        The average short rate is compared with the formula at every time step. There is no noise in this average,
        because the random numbers have the mean 0 exactly.
    """
    if run.is_equity:
        return None
    deviation = np.mean(run.paths["R"], axis=0) - run.model["mean"](run.time)
    return compare(deviation[1:], NUMERICAL_PRECISION, "absolute", at_times(run.time[1:]))


def check_short_rate_variance(run: Run) -> TestResult | None:
    r"""
    Variance of the short rate

    Background
        The volatility spreads the short rates out, and the mean reversion pulls them back together. The variance
        therefore grows at first and then approaches $\sigma^2/(2a)$:

        $$\mathrm{Var}[r(t)] = \sigma^2 \, \frac{1 - e^{-2 a t}}{2 a}$$

    Test
        The variance over all scenarios is divided by this formula at every time step. The ratio must be 1, and its
        standard error is $\sqrt{2/(n-1)}$.
    """
    if run.is_equity:
        return None
    z_scores = calculate_variance_z_score(run.paths["R"][:, 1:], run.model["variance"](run.time[1:]))
    return compare(z_scores, Z_SCORE_MAX, "standard errors", at_times(run.time[1:]))


def check_short_rate_distribution(run: Run) -> TestResult | None:
    r"""
    Normal distribution of the short rate

    Background
        The short rate of both models is normally distributed. It can therefore also be negative.

        $$\frac{r(t) - \mathbb{E}[r(t)]}{\sqrt{\mathrm{Var}[r(t)]}} \sim N(0,1)$$

    Test
        The KS statistic of this variable is calculated at a few selected times. It must be below 2.5.
    """
    if run.is_equity:
        return None
    time = run.time[run.selected]
    standardised = (run.paths["R"][:, run.selected] - run.model["mean"](time)) / np.sqrt(run.model["variance"](time))
    return compare([calculate_ks_statistic(column) for column in standardised.T], KS_MAX, "KS statistic", at_times(time))


def check_mean_reversion(run: Run) -> TestResult | None:
    r"""
    Mean reversion

    Background
        A high short rate today makes a high short rate tomorrow more likely. Mean reversion lets this link fade over
        time, at the speed $a$. For two times $s < t$:

        $$\mathrm{Cov}[r(s), r(t)] = e^{-a (t-s)} \, \mathrm{Var}[r(s)]$$

    Test
        The covariance over all scenarios is compared with the formula for pairs of selected times, and the difference
        is divided by its standard error.
    """
    if run.is_equity or len(run.selected) < 2:
        return None
    s, t = run.selected[:-1], run.selected[1:]
    variance = run.model["variance"](run.time)
    expected = np.exp(-run.model["a"] * (run.time[t] - run.time[s])) * variance[s]
    z_scores = calculate_covariance_z_score(run.paths["R"][:, s], run.paths["R"][:, t], expected, variance[s], variance[t])
    return compare(z_scores, Z_SCORE_MAX, "standard errors", [f"t = {x:.4g} and {y:.4g}" for x, y in zip(run.time[s], run.time[t])])


def check_rate_and_discount_factor(run: Run) -> TestResult | None:
    r"""
    Link between the short rate and the discount factor

    Background
        If rates were high along a scenario, its discount factor is low. The strength of this link follows from the
        model:

        $$\mathrm{Cov}[r(t), \ln D(t)] = -\frac{\sigma^2}{2} B(t)^2, \quad B(t) = \frac{1 - e^{-a t}}{a}$$

    Test
        The covariance over all scenarios is compared with the formula at every time step, and the difference is
        divided by its standard error.
    """
    if run.is_equity:
        return None
    time = run.time[1:]
    z_scores = calculate_covariance_z_score(run.paths["R"][:, 1:], run.log_asset[:, 1:], -run.model["covariance"](time),
                                            run.model["variance"](time), run.log_variance(time))
    return compare(z_scores, Z_SCORE_MAX, "standard errors", at_times(time))


def check_percentiles(run: Run) -> TestResult:
    r"""
    Percentiles

    Background
        A percentile is a value that a given share $p$ of the scenarios stays below. It follows from the percentile
        $z_p$ of the standard normal distribution:

        Hull-White and Vasicek: $$r_p(t) = \mathbb{E}[r(t)] + z_p \sqrt{\mathrm{Var}[r(t)]}$$

        Black-Scholes: $$S_p(t) = \frac{1}{P(0,t)} \, e^{-V(t)/2 + z_p \sqrt{V(t)}}$$

    Test
        At a few selected times, the scenarios below the formula are counted. Their share must be $p$, and its standard
        error is $\sqrt{p(1-p)/n}$. A percentile is only tested if at least 25 scenarios are expected beyond it.
    """
    if run.is_equity:
        values, center, width = run.paths["S"], np.exp(-run.log_variance(run.time) / 2) / run.bond_price, np.sqrt(run.log_variance(run.time))
        expected = np.array([center * np.exp(z * width) for z in normal_quantile(PERCENTILES)])
    else:
        values, center, width = run.paths["R"], run.model["mean"](run.time), np.sqrt(run.model["variance"](run.time))
        expected = np.array([center + z * width for z in normal_quantile(PERCENTILES)])

    is_tested = run.num_paths * np.minimum(PERCENTILES, 1 - PERCENTILES) >= 25 - 1e-9
    z_scores, locations, rows = [], [], {}
    for i in run.selected:
        for p, percentile in zip(PERCENTILES[is_tested], expected[is_tested, i]):
            z_scores.append((np.mean(values[:, i] < percentile) - p) / np.sqrt(p * (1 - p) / run.num_paths))
            locations.append(f"{p:.1%} at t = {run.time[i]:.4g}")
        rows[f"{run.time[i]:.4g}, simulated"] = np.quantile(values[:, i], PERCENTILES)
        rows[f"{run.time[i]:.4g}, formula"] = expected[:, i]
    table = pd.DataFrame(rows, index=[f"{p:.1%}" for p in PERCENTILES]).T.rename_axis("Year")

    return compare(z_scores, Z_SCORE_MAX, "standard errors", locations, table=table,
                   chart={"time": run.time, "is_equity": run.is_equity, "simulated": np.quantile(values, PERCENTILES[1:6], axis=0), "expected": expected[[1, 3, 5]]})


# Martingale

def summarise_difference(strategy: str, difference: ndarray, limit_mean_bps: float = 50, limit_max_bps: float = 100) -> list:
    """
    Row of the table "Differences in basis points", with the limits of the repository Validation_Economic_Stochastic_Generator:
    the mean and the maximum over time of the absolute difference between the average and its expected value.
    """
    mean, largest = np.mean(np.abs(difference)) * 1e4, np.max(np.abs(difference)) * 1e4
    return [strategy, mean, limit_mean_bps, largest, limit_max_bps, "yes" if mean < limit_mean_bps and largest < limit_max_bps else "no"]


def calculate_asset_standard_error(run: Run) -> ndarray:
    """
    Standard error of the average of A(t) at every time step after 0. It uses the exact standard deviation
    sqrt(exp(V(t)) - 1), because the sample standard deviation is unreliable for a large variance.
    """
    with np.errstate(over="ignore"): # An extreme variance gives an infinite standard error and a warning in the report
        return np.sqrt(np.expm1(run.log_variance(run.time[1:])) / run.num_paths)


def check_martingale(run: Run) -> TestResult:
    r"""
    Martingale test

    Background
        This is the central test of risk-neutral scenarios. No investment earns more than the risk-free rate on average,
        so the average of the discounted asset stays at 1:

        $$\mathbb{E}[A(t)] = 1$$

        - Hull-White and Vasicek: $A(t) = D(t) / P(0,t)$. The average discount factor is the price of a bond.
        - Black-Scholes: $A(t) = P(0,t) \, S(t)$. The index grows with the risk-free rate on average.

    Test
        The average $\bar{A}(t)$ over all scenarios is compared with 1 at every time step, and the difference is divided
        by its standard error:

        $$z(t) = \frac{\bar{A}(t) - 1}{\sqrt{(e^{V(t)} - 1) / n}}$$
    """
    time = run.time[1:]
    average = np.mean(np.exp(run.log_asset[:, 1:]), axis=0)
    standard_error = calculate_asset_standard_error(run)
    if run.is_equity:
        criteria = summarise_difference("Total-return index", average - 1)
    else:
        criteria = summarise_difference("Discount factor", (average - 1) * run.bond_price[1:], 500, 300)

    return compare((average - 1) / standard_error, Z_SCORE_MAX, "standard errors", at_times(time),
                   chart={"time": time, "average": average, "standard_error": standard_error}, criteria=[criteria])


def check_conditional_martingale(run: Run) -> TestResult | None:
    r"""
    Martingale test from a future date

    Background
        The martingale property must also hold for an investor who starts at a later time $s$ and already knows the short
        rate or the index of that time. The growth $G$ of the discounted asset from $s$ to $t$ has the average 1:

        $$\mathbb{E}[G(s,t) \, | \, \mathrm{situation\ at\ } s] = 1$$

        - Hull-White and Vasicek: $G(s,t) = D(t) / (D(s) \, P(s,t))$, with the bond price $P(s,t)$ at time $s$.
        - Black-Scholes: $G(s,t) = A(t) / A(s)$.

    Test
        The scenarios are split into a lower and an upper half, by their short rate or index at time $s$. The average
        of $G$ must be 1 in each half. The test above can miss an error that cancels out between the two halves.
    """
    state = run.paths["S"] if run.is_equity else run.paths["R"]
    z_scores, locations = [], []
    for s, t in zip(run.selected[:-1], run.selected[1:]):
        start, end = run.time[s], run.time[t]
        if run.is_equity:
            log_growth = run.log_asset[:, t] - run.log_asset[:, s]
        else:
            log_growth = np.log(run.paths["M"][:, t] / run.paths["M"][:, s]) - calculate_log_bond_price(run.model, start, end - start, state[:, s])
        with np.errstate(over="ignore"):
            standard_deviation = np.sqrt(np.expm1(run.log_variance(end - start)))
        is_low = state[:, s] < np.median(state[:, s])
        for name, half in [("lower", is_low), ("upper", ~is_low)]:
            z_scores.append(float(calculate_mean_z_score(np.exp(log_growth[half]), 1.0, standard_deviation)))
            locations.append(f"{name} half, t = {start:.4g} to {end:.4g}")
    if not z_scores:
        return None
    return compare(z_scores, Z_SCORE_MAX, "standard errors", locations)


def check_buy_and_hold(run: Run) -> TestResult | None:
    r"""
    Buy-and-hold strategy

    Background
        An investor buys bonds of $K$ years and reinvests the whole payoff every time they mature. This strategy cannot
        earn more than the risk-free rate on average. With maturity dates $T_0, T_1, ..., T_m$, the discounted value $W$ of 1
        invested is a product of $m$ growths $G$, and its average is 1:

        $$W = G(T_0,T_1) \, G(T_1,T_2) \cdots G(T_{m-1},T_m), \quad G(s,t) = \frac{D(t)}{D(s) \, P(s,t)}$$

    Test
        The average of $W$ is compared with 1 for bonds of 1 to 5 years, every start date and every maturity date. The
        growths are independent, so the standard error is $\sqrt{(e^{m V(K)} - 1)/n}$.
    """
    if run.is_equity: # The rates are deterministic, so the strategy is exact by construction
        return None
    z_scores, locations, criteria, chart = [], [], [], []
    for term, num_steps in select_strategy_terms(run.time):
        log_growth = calculate_log_bond_growth(run.model, run.time, run.paths["R"], np.log(run.paths["M"]), num_steps)
        num_starts = log_growth.shape[1]
        average = np.mean(np.exp(roll_bonds(log_growth, num_steps)), axis=0)
        num_bonds = np.arange(num_starts) // num_steps + 1
        with np.errstate(over="ignore"):
            standard_error = np.sqrt(np.expm1(num_bonds * run.log_variance(term)) / run.num_paths)

        z_scores.append((average - 1) / standard_error)
        locations += [f"{term:.4g} year bonds, t = {run.time[i % num_steps]:.4g} to {run.time[i + num_steps]:.4g}" for i in range(num_starts)]
        criteria.append(summarise_difference(f"Buy-and-hold, {term:.4g} year bonds", average - 1))
        # The chart shows the strategy that starts at time 0
        chart.append({"label": f"{term:.4g} year bonds", "time": run.time[num_steps::num_steps], "average": average[::num_steps], "standard_error": standard_error[::num_steps]})
    if not z_scores:
        return None
    return compare(np.concatenate(z_scores), Z_SCORE_MAX, "standard errors", locations, criteria=criteria, chart={"strategies": chart})


def check_forward_return(run: Run) -> TestResult | None:
    r"""
    Forward return strategy

    Background
        At time $s$, an investor borrows 1 for $K$ years and invests it for $K+1$ years. This costs nothing and locks in
        the forward rate of the last year. The strategy must not make a profit on average. After discounting, the
        payoff of each bond is the growth $G$ of the buy-and-hold strategy above, so the average profit is:

        $$\mathbb{E}[G(s,s+K+1) - G(s,s+K)] = 0$$

    Test
        The average profit is divided by its standard error, for $K$ from 1 to 4 and every start date $s$. The standard
        error uses the standard deviation of the profit over all scenarios.
    """
    if run.is_equity: # The rates are deterministic, so the strategy is exact by construction
        return None
    z_scores, locations, criteria, chart = [], [], [], []
    short_term, short_growth = None, None
    for term, num_steps in select_strategy_terms(run.time):
        growth = np.exp(calculate_log_bond_growth(run.model, run.time, run.paths["R"], np.log(run.paths["M"]), num_steps))
        if short_growth is not None:
            num_starts = growth.shape[1]
            profit = growth - short_growth[:, :num_starts]
            average = np.mean(profit, axis=0)
            standard_error = np.std(profit, axis=0, ddof=1) / np.sqrt(run.num_paths)

            name = f"{short_term:.4g} to {term:.4g} years"
            z_scores.append(average / standard_error)
            locations += [f"{name}, t = {t:.4g}" for t in run.time[:num_starts]]
            criteria.append(summarise_difference(f"Forward return, {name}", average))
            chart.append({"label": name, "time": run.time[:num_starts], "average": average, "standard_error": standard_error})
        short_term, short_growth = term, growth
    if not z_scores:
        return None
    return compare(np.concatenate(z_scores), Z_SCORE_MAX, "standard errors", locations, criteria=criteria, chart={"strategies": chart})


def check_number_of_scenarios(run: Run) -> TestResult:
    r"""
    Enough scenarios

    Background
        The average of $n$ scenarios has noise. Its size relative to the expected value is the standard error of the
        martingale test. Four times as many scenarios halve it:

        $$SE(t) = \sqrt{\frac{e^{V(t)} - 1}{n}}$$

    Test
        The standard error must be below 10% at every time step. If it is larger, the other tests can miss errors and the
        result is a warning. The table shows how many scenarios would bring 3 standard errors below 1%.
    """
    if run.sigma == 0:
        return TestResult(0.0, STANDARD_ERROR_MAX, "relative", "all scenarios are the same, so the tests of random scenarios are skipped", "INFO")
    time, i = run.time[1:], run.selected - 1
    standard_error = calculate_asset_standard_error(run)
    average = np.mean(np.exp(run.log_asset[:, run.selected]), axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        table = pd.DataFrame({
            "Average of A": average,
            "Difference (%)": (average - 1) * 100,
            "Standard error (%)": standard_error[i] * 100,
            "Difference (bps per year)": np.log(average) / time[i] * 1e4,
            "Scenarios needed": np.ceil(run.num_paths * (3 * standard_error[i] / 0.01)**2)},
            index=pd.Index([f"{t:.4g}" for t in time[i]], name="Year"))

    # Average over the first scenarios, for an increasing number of scenarios
    final_asset = np.exp(run.log_asset[:, -1])
    counts = np.unique(np.linspace(max(run.num_paths // 50, 2), run.num_paths, 400).astype(int))
    running_average = (np.cumsum(final_asset) / np.arange(1, run.num_paths + 1))[counts - 1]
    result = compare(standard_error, STANDARD_ERROR_MAX, "relative", at_times(time), table=table,
                     chart={"year": time[-1], "counts": counts, "average": running_average, "standard_error": standard_error[-1] * np.sqrt(run.num_paths / counts)})
    result.status = "PASS" if result.status == "PASS" else "WARNING"
    return result


# Prices

def check_future_bond_prices(run: Run) -> TestResult | None:
    r"""
    Future bond prices

    Background
        At time $s$, a bond with maturity $s + \tau$ has the price $P(s,s+\tau)$, which depends on the short rate of the
        scenario. Its discounted value is on average the price that is paid for the bond today:

        $$\mathbb{E}[D(s) \, P(s,s+\tau)] = P(0,s+\tau)$$

    Test
        The average over all scenarios is compared with the price today, for every whole year $s$ and remaining maturities
        $\tau$ of 1, 5, 10 and 20 years. The difference is divided by its standard error.
    """
    if run.is_equity:
        return None
    s, short_rate, discount = run.time[run.expiry_steps], run.paths["R"][:, run.expiry_steps], run.paths["M"][:, run.expiry_steps]
    z_scores, locations = [], []
    for tau in BOND_TENORS:
        discounted_price = discount * np.exp(calculate_log_bond_price(run.model, s, tau, short_rate))
        expected = run.model["price"](s + tau)
        with np.errstate(over="ignore"):
            standard_deviation = expected * np.sqrt(np.expm1(run.log_variance(s + tau) - run.log_variance(tau)))
        z_scores.append(calculate_mean_z_score(discounted_price, expected, standard_deviation))
        locations += [f"{tau} year bond at t = {t:.4g}" for t in s]
    return compare(np.concatenate(z_scores), Z_SCORE_MAX, "standard errors", locations)


def check_put_options(run: Run) -> TestResult:
    r"""
    Put options

    Background
        A put option pays $\max(K - X(s), 0)$ at its expiry $s$, where $K$ is the strike. For Black-Scholes, $X$ is the equity
        index. For Hull-White and Vasicek, $X$ is the price of a bond with 10 years left. The scenarios must give the same
        price as the closed formula:

        $$\mathrm{Put} = \mathbb{E}[D(s) \, \max(K - X(s), 0)] = P(0,s) \left( K \, N(-d_2) - F \, N(-d_1) \right)$$

        $$d_1 = \frac{\ln(F/K)}{v} + \frac{v}{2}, \quad d_2 = d_1 - v$$

        $F$ is the forward price of $X$, $v$ the standard deviation of $\ln X(s)$ and $N$ the normal distribution. Options depend on
        the whole distribution, and not only on its average. The price of a call follows from the put and the martingale test.

    Test
        The average discounted payoff is compared with the formula, for every whole year $s$ and three strikes: the forward
        price, and one standard deviation below and above it. The difference is divided by its standard error.
    """
    s, bond_price = run.time[run.expiry_steps], run.bond_price[run.expiry_steps]
    discount = run.paths["M"][:, run.expiry_steps]
    # Mean and variance of the logarithm of the discount factor and of X, and their covariance
    if run.is_equity:
        asset, forward = run.paths["S"][:, run.expiry_steps], 1 / bond_price
        variance = run.log_variance(s)
        moments = [np.log(bond_price), 0.0, np.log(forward) - variance / 2, variance, 0.0]
    else:
        B = calculate_duration(run.model["a"], OPTION_TENOR)
        asset = np.exp(calculate_log_bond_price(run.model, s, OPTION_TENOR, run.paths["R"][:, run.expiry_steps]))
        forward = run.model["price"](s + OPTION_TENOR) / bond_price
        variance = B**2 * run.model["variance"](s)
        moments = [np.log(bond_price) - run.log_variance(s) / 2, run.log_variance(s),
                   calculate_log_bond_price(run.model, s, OPTION_TENOR, run.model["mean"](s)), variance, B * run.model["covariance"](s)]

    z_scores, locations = [], []
    for name, shift in [("strike at the money", 0), ("strike -1 sd", -1), ("strike +1 sd", 1)]:
        log_strike = np.log(forward) + shift * np.sqrt(variance)
        with np.errstate(over="ignore", invalid="ignore"):
            price, standard_deviation = calculate_put_price(*moments, log_strike)
        standard_deviation = np.where(np.isfinite(standard_deviation), standard_deviation, np.inf) # Overflow for an extreme variance
        payoff = discount * np.maximum(np.exp(log_strike) - asset, 0)
        z_scores.append(calculate_mean_z_score(payoff, price, standard_deviation))
        locations += [f"expiry {t:.4g}, {name}" for t in s]
        if shift == 0:
            # The at-the-money price is P(0,s) F (2 N(v/2) - 1), which gives v
            level = np.clip(0.5 + np.mean(payoff, axis=0) / (2 * bond_price * forward), 0.5, 1 - 1e-12)
            implied_volatility = 2 * normal_quantile(level) / np.sqrt(s)
    return compare(np.concatenate(z_scores), Z_SCORE_MAX, "standard errors", locations,
                   chart={"is_equity": run.is_equity, "expiry": s, "implied": implied_volatility, "expected": np.sqrt(variance / s)})


# Output

def check_output_size(run: Run) -> TestResult:
    r"""
    Number of scenarios and time steps

    Background
        The table of a run has one row for each scenario (`NoOfPaths`) and one column for each time step
        (`NoOfSteps`), plus one column for time 0.

    Test
        The rows and columns are counted.
    """
    expected = (run.num_paths, run.parameters["num_steps"] + 1)
    return compare(np.subtract(run.table.shape, expected), 1, "rows or columns")


def check_time_grid(run: Run) -> TestResult:
    r"""
    Time grid

    Background
        The time runs from 0 to `T` in `NoOfSteps` equal steps:

        $$t_j = j \cdot \frac{T}{\mathrm{NoOfSteps}}$$

    Test
        The column names of the table are compared with these times.
    """
    expected = np.arange(run.table.shape[1]) * run.parameters["end_time"] / run.parameters["num_steps"]
    return compare(run.table.columns.to_numpy(dtype=float) - expected, NUMERICAL_PRECISION, "years")


def check_valid_values(run: Run) -> TestResult:
    r"""
    Valid values

    Background
        Discount factors and indices are always positive numbers.

    Test
        Values that are missing, infinite, zero or negative are counted. There must be none.
    """
    values = run.table.to_numpy()
    return compare(np.sum(~(np.isfinite(values) & (values > 0))), 1, "values")


def check_starting_value(run: Run) -> TestResult:
    r"""
    Starting value

    Background
        All scenarios start today from the same value:

        $$D(0) = 1 \quad \mathrm{and} \quad S(0) = 1$$

    Test
        The first column of the table is compared with 1.
    """
    return compare(run.table.to_numpy()[:, 0] - 1, NUMERICAL_PRECISION, "absolute")


def check_reproducible(run: Run) -> TestResult:
    r"""
    Reproduced from the seed

    Background
        A computer calculates its random numbers from a starting number, the `seed`. The same seed always gives the same
        scenarios.

    Test
        The run is simulated a second time with the same seed and compared with the table. The other tests use this second
        simulation, because it also contains the short rate. This test shows that their results apply to the table.
    """
    values = run.table.to_numpy()
    simulated = run.paths["I"] if run.parameters["curve_type"] == "I" else run.paths["M"]
    difference = np.max(np.abs(values / simulated - 1)) if values.shape == simulated.shape else np.nan
    return compare(difference, NUMERICAL_PRECISION, "relative")


def check_index_and_discount_factor(run: Run) -> TestResult:
    r"""
    Index and discount factor

    Background
        For Hull-White and Vasicek, the index is a bank account that earns the short rate. It is the inverse of the
        discount factor. For Black-Scholes, rates are not random, so the discount factor is the same in all scenarios.

        $$I(t) = \frac{1}{D(t)}$$

    Test
        For Hull-White and Vasicek, $I(t) \, D(t)$ is compared with 1. For Black-Scholes, the largest and the smallest discount
        factor of every time step are compared.
    """
    if run.is_equity:
        return compare(np.ptp(run.paths["M"], axis=0), NUMERICAL_PRECISION, "absolute", at_times(run.time))
    return compare(np.max(np.abs(run.paths["I"] * run.paths["M"] - 1), axis=0), NUMERICAL_PRECISION, "absolute", at_times(run.time))


def check_repeated_scenarios(run: Run) -> TestResult | None:
    r"""
    No repeated scenarios

    Background
        Every scenario is a new random draw, so two scenarios never end at exactly the same value.

    Test
        Scenarios that end at the same value as another scenario are counted. There must be none.
    """
    if run.sigma == 0: # All scenarios are the same
        return None
    return compare(run.num_paths - len(np.unique(run.paths["I"][:, -1])), 1, "scenarios")


def check_output_file(output_file: str, scenarios: pd.DataFrame) -> TestResult:
    r"""
    Output file

    Background
        The scenarios are written to `run.csv`. Nothing must be lost or rounded on the way.

    Test
        The file is read again and compared with the simulated scenarios. The test fails if a run, a scenario or a time
        step is missing.
    """
    written = pd.read_csv(output_file, index_col=[0, 1, 2])
    is_complete = (written.index.equals(scenarios.index) and written.shape == scenarios.shape
                   and np.allclose(written.columns.astype(float), scenarios.columns.astype(float)))
    difference = np.max(np.abs(written.to_numpy() / scenarios.to_numpy() - 1)) if is_complete else np.nan
    return compare(difference, 1e-12, "relative")


# The chapters of the report

CHAPTERS = {
    "Term structure": [check_published_curve, check_price_today, check_ultimate_forward_rate, check_epsilon, check_vasicek_curve],
    "Without volatility": [check_scenarios_without_volatility, check_short_rate_without_volatility, check_rolled_bonds_without_volatility],
    "Random numbers": [check_noise_mean, check_noise_variance, check_noise_skewness, check_noise_kurtosis, check_noise_distribution,
                       check_noise_over_time, check_noise_between_scenarios, check_independent_runs],
    "Distribution": [check_log_mean, check_log_variance, check_log_distribution, check_short_rate_mean, check_short_rate_variance,
                     check_short_rate_distribution, check_mean_reversion, check_rate_and_discount_factor, check_percentiles],
    "Martingale": [check_martingale, check_conditional_martingale, check_buy_and_hold, check_forward_return, check_number_of_scenarios],
    "Prices": [check_future_bond_prices, check_put_options],
    "Output": [check_output_size, check_time_grid, check_valid_values, check_starting_value, check_reproducible,
               check_index_and_discount_factor, check_repeated_scenarios, check_output_file],
}
RANDOM_CHAPTERS = ["Random numbers", "Distribution", "Martingale", "Prices"] # Only meaningful if sigma > 0
TESTS_OF_ALL_RUNS = [check_independent_runs, check_output_file]


def read_section(test) -> dict:
    """Splits the docstring of a test into its name, background and test."""
    name, text = inspect.getdoc(test).split("\n\nBackground\n")
    background, description = text.split("\n\nTest\n")
    return {"name": name, "background": inspect.cleandoc(background), "test": inspect.cleandoc(description)}


def validate_run(run_id, row: pd.Series, modeling_parameters: dict, curve_parameters: dict, table: pd.DataFrame) -> dict:
    """
    Runs all tests for one row of Parameters.csv.

    Args:
        run_id: Calibration_ID of the run.
        row (Series): row of Parameters.csv.
        modeling_parameters (dict): model parameters from read_model_input. The seed must not be None.
        curve_parameters (dict): Smith-Wilson calibration from read_model_input.
        table (DataFrame): scenarios of the run, as written to the output file.

    Returns:
        dict: name of the run, results (list of TestResult) and noise (recovered random numbers, None if sigma = 0).
    """
    run = prepare_run(run_id, row, modeling_parameters, curve_parameters, table)
    results = []
    for chapter, tests in CHAPTERS.items():
        for test in tests:
            is_skipped = run.sigma == 0 and chapter in RANDOM_CHAPTERS and test is not check_number_of_scenarios
            if test in TESTS_OF_ALL_RUNS or is_skipped:
                continue
            result = test(run)
            if result is not None:
                result.name = read_section(test)["name"]
                results.append(result)
    return {"name": run.name, "results": results, "noise": run.noise}


def validate_all_runs(validations: list, output_file: str, scenarios: pd.DataFrame) -> list:
    """Runs the tests that need more than one run or the output file. Returns a list of TestResult."""
    noise = {validation["name"]: validation["noise"] for validation in validations if validation["noise"] is not None}
    results = []
    for test, result in [(check_independent_runs, check_independent_runs(noise)), (check_output_file, check_output_file(output_file, scenarios))]:
        if result is not None:
            result.name = read_section(test)["name"]
            results.append(result)
    return results
