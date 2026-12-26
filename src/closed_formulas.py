"""
Closed formulas of the three models, used by the validation and by the calibration.
"""
from statistics import NormalDist
import numpy as np
from numpy import ndarray
from term_structure import calculate_instantaneous_forward_rate

normal_cdf = np.vectorize(NormalDist().cdf, otypes=[float])
normal_quantile = np.vectorize(NormalDist().inv_cdf, otypes=[float])


def calculate_duration(mean_reversion_rate: float, tau: ndarray) -> ndarray:
    """B(tau) = (1 - exp(-a tau)) / a, the sensitivity of a zero-coupon bond to the short rate."""
    return -np.expm1(-mean_reversion_rate * tau) / mean_reversion_rate


def integrate_squared_duration(mean_reversion_rate: float, time: ndarray) -> ndarray:
    """
    Integral of B(u)^2 over [0, t], where sigma^2 times this integral is the variance of the
    integrated short rate. The generator uses a closed formula for it (integral_variance.py).
    The validation calculates it with Gauss-Legendre quadrature, so that an error in the
    closed formula would be found.
    """
    nodes, weights = np.polynomial.legendre.leggauss(200)
    time = np.asarray(time, dtype=float)
    u = time[..., np.newaxis] * 0.5 * (nodes + 1)
    return 0.5 * time * (calculate_duration(mean_reversion_rate, u)**2 @ weights)


def build_rate_model(modeling_parameters: dict, zero_coupon_price: callable) -> dict:
    """
    Closed-form solution of the Hull-White and Vasicek models. In both models, the short rate is
    r(t) = m(t) + x(t), where dx = -a x dt + sigma dW and a is the mean reversion speed (gamma in
    the Vasicek model). The models only differ in the mean m(t) and in the initial curve P(0,t):

        Hull-White:  P(0,t) is the input term structure,  m(t) = f(0,t) + sigma^2/2 B(t)^2
        Vasicek:     m(t) = mu + (r(0) - mu) exp(-gamma t),
                     P(0,t) = exp(-integral of m over [0, t] + V(t)/2)

    Everything else is the same function of P(0,t), m(t), a and sigma, so both models are
    validated with the same tests.

    Returns:
        dict: the numbers a and sigma and the functions of time price (P(0,t)), mean (m(t)),
            variance (of r(t)), integral_variance (V(t), variance of the integral of r) and
            covariance (of r(t) and its integral).
    """
    sigma = modeling_parameters["sigma"]
    tolerance = modeling_parameters["tolerance"]
    if modeling_parameters["run_type"] == "HW":
        a = modeling_parameters["a"]
    else:
        a = modeling_parameters["gamma"]

    variance = lambda t: sigma**2 * -np.expm1(-2 * a * t) / (2 * a)
    integral_variance = lambda t: sigma**2 * integrate_squared_duration(a, t)
    covariance = lambda t: sigma**2 / 2 * calculate_duration(a, t)**2

    if modeling_parameters["run_type"] == "HW":
        price = zero_coupon_price
        mean = lambda t: calculate_instantaneous_forward_rate(t, zero_coupon_price, tolerance) + sigma**2 / 2 * calculate_duration(a, t)**2
    else:
        mu = modeling_parameters["mu"]
        r0 = calculate_instantaneous_forward_rate(0.0, zero_coupon_price, tolerance)[0]
        mean = lambda t: mu + (r0 - mu) * np.exp(-a * t)
        price = lambda t: np.exp(-mu * t - (r0 - mu) * calculate_duration(a, t) + integral_variance(t) / 2)

    return {"a": a, "sigma": sigma, "price": price, "mean": mean, "variance": variance,
            "integral_variance": integral_variance, "covariance": covariance}


def calculate_log_bond_price(model: dict, S: ndarray, tau: float, short_rate: ndarray) -> ndarray:
    """
    Logarithm of the price at time S of a zero-coupon bond that matures at S + tau, given r(S):

        ln P(S,S+tau) = ln(P(0,S+tau)/P(0,S)) - B (r(S) - f(0,S)) - B^2 Var[r(S)] / 2

    where B = (1-exp(-a tau))/a and f(0,S) = m(S) - sigma^2/2 B(S)^2 is the forward rate.
    """
    B = calculate_duration(model["a"], tau)
    forward_rate = model["mean"](S) - model["covariance"](S)
    return (np.log(model["price"](S + tau) / model["price"](S)) - B * (short_rate - forward_rate)
            - B**2 * model["variance"](S) / 2)


def calculate_put_price(mean_x, var_x, mean_y, var_y, cov_xy, log_strike) -> tuple:
    """
    Closed-form price of a put option, E[exp(X) max(K - exp(Y), 0)], and the standard deviation of
    its discounted payoff. X is the logarithm of the discount factor and Y the logarithm of the
    asset price. X and Y are jointly normal in all three models. Both results follow from

        E[exp(p X + q Y) 1{Y < k}] = exp(m + s^2/2) N((k - E[Y] - Cov(pX + qY, Y)) / sd(Y))

    where m and s^2 are the mean and the variance of p X + q Y, and k = ln K. Puts are used
    instead of calls because their payoff cannot exceed the strike, which gives less Monte Carlo
    noise. The price of a call then follows from the put-call parity and the martingale test.
    """
    def expectation(p, q):
        exponent = p * mean_x + q * mean_y + 0.5 * (p**2 * var_x + 2 * p * q * cov_xy + q**2 * var_y)
        return np.exp(exponent) * normal_cdf((log_strike - mean_y - p * cov_xy - q * var_y) / np.sqrt(var_y))

    strike = np.exp(log_strike)
    price = strike * expectation(1, 0) - expectation(1, 1)
    second_moment = strike**2 * expectation(2, 0) - 2 * strike * expectation(2, 1) + expectation(2, 2)
    return price, np.sqrt(second_moment - price**2)
