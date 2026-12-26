import pytest
import numpy as np
from hull_white import calculate_hull_white_paths
from vasicek import calculate_vasicek_paths

SIGMA = 0.008
Z_SCORE_MAX = 4.5

def flat_curve(t):
    return np.exp(-0.03 * np.asarray(t, dtype=float))  # Constant yield of 3%

# Paths of each model for a mean reversion speed a. For Vasicek, mu = r(0) = 3%, so that
# the mean of the integrated short rate is 0.03 t.
SIMULATIONS = {
    "HW": lambda a: calculate_hull_white_paths(10000, 600, 50, flat_curve, a, SIGMA, 0.01, rng=0),
    "V": lambda a: calculate_vasicek_paths(10000, 600, 50, flat_curve, 0.03, SIGMA, a, 0.01, rng=0),
}

@pytest.mark.parametrize("model", SIMULATIONS)
@pytest.mark.parametrize("a", [1e-5, 1e-8, 1e-12])
def test_small_mean_reversion_discount_factor(model, a):
    # For a -> 0, the variance of ln D(t) tends to sigma^2 t^3/3. The mean of D(t) is P(0,t)
    # for Hull-White, and P(0,t) exp(variance/2) for Vasicek with mu = r(0).
    paths = SIMULATIONS[model](a)
    t, D = paths["time"][1:], paths["M"][:, 1:]
    n = D.shape[0]
    variance = SIGMA**2 * t**3 / 3
    simulated = np.var(np.log(D), axis=0, ddof=1)
    assert np.max(np.abs(simulated / variance - 1)) < Z_SCORE_MAX * np.sqrt(2 / (n - 1))
    expected = flat_curve(t) * (np.exp(variance / 2) if model == "V" else 1)
    z = (np.mean(D, axis=0) - expected) / (np.std(D, axis=0, ddof=1) / np.sqrt(n))
    assert np.max(np.abs(z)) < Z_SCORE_MAX
