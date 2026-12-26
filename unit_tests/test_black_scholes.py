import pytest
import numpy as np
from black_scholes import calculate_black_scholes_paths

# Define a simple zero-coupon bond price function for testing
@pytest.fixture
def zero_coupon_bond_prices():
    return lambda t: np.exp(-0.03 * np.asarray(t, dtype=float))  # Example yield curve: constant yield of 3%

@pytest.mark.parametrize("parameters", [
    {"num_paths": 0},
    {"num_steps": 0},
    {"end_time": 0},
    {"end_time": -5},
    {"volatility": -0.2},
])
def test_black_scholes_paths_invalid_input(zero_coupon_bond_prices, parameters):
    # Invalid parameters must raise a ValueError before any simulation
    valid = {"num_paths": 10, "num_steps": 12, "end_time": 1, "volatility": 0.2}
    valid.update(parameters)
    with pytest.raises(ValueError):
        calculate_black_scholes_paths(function_zero_coupon_price=zero_coupon_bond_prices, **valid)

def test_black_scholes_paths_zero_volatility_allowed(non_flat_curve):
    # sigma = 0 is valid and gives the deterministic index 1/P(0,t) for every path
    paths = calculate_black_scholes_paths(10, 360, 30, non_flat_curve["price"], 0.0, rng=0)
    assert np.allclose(paths["S"], 1 / non_flat_curve["price"](paths["time"]), rtol=1e-12, atol=0)

# Distribution of the simulated index (sigma > 0)

SIGMA = 0.2
Z_SCORE_MAX = 4.5

@pytest.fixture
def discounted_index(non_flat_curve):
    # Time points t > 0 and the discounted index X(t) = P(0,t) S(t). The discount factors come
    # from the closed-form curve, not from the output of the simulation.
    paths = calculate_black_scholes_paths(20000, 120, 10, non_flat_curve["price"], SIGMA, rng=0)
    t = paths["time"][1:]
    return t, non_flat_curve["price"](t) * paths["S"][:, 1:]

def test_black_scholes_discounted_index_is_martingale(discounted_index):
    # E[P(0,t) S(t)] = S(0) = 1 at every time step
    t, X = discounted_index
    standard_error = np.std(X, axis=0, ddof=1) / np.sqrt(X.shape[0])
    z = (np.mean(X, axis=0) - 1) / standard_error
    assert np.max(np.abs(z)) < Z_SCORE_MAX

def test_black_scholes_variance_of_log_index(discounted_index):
    # ln(P(0,t) S(t)) is normally distributed with variance sigma^2 t
    t, X = discounted_index
    theoretical = SIGMA**2 * t
    simulated = np.var(np.log(X), axis=0, ddof=1)
    # Standard error of the sample variance of a normal variable
    standard_error = theoretical * np.sqrt(2 / (X.shape[0] - 1))
    assert np.max(np.abs(simulated - theoretical) / standard_error) < Z_SCORE_MAX
