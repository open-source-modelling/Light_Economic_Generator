from decimal import Decimal, localcontext
import pytest
import numpy as np
from integral_variance import calculate_integral_variance

def exact_variance(a, t):
    # The closed formula with 60 digits, so that the cancellation does not matter
    with localcontext() as context:
        context.prec = 60
        a, t = Decimal(a), Decimal(t)
        return float((t - 2 * (1 - (-a * t).exp()) / a + (1 - (-2 * a * t).exp()) / (2 * a)) / a**2)

@pytest.mark.parametrize("a", [1e-12, 1e-8, 1e-5, 1e-3, 0.05, 0.3, 2.0])
def test_integral_variance_matches_exact_value(a):
    # The time points give values of a t on both sides of the limit of the power series
    t = np.array([1/252, 1/12, 1, 10, 50, 0.0999/a, 0.1001/a])
    expected = [exact_variance(a, value) for value in t]
    assert np.allclose(calculate_integral_variance(a, t), expected, rtol=1e-12, atol=0)

def test_integral_variance_at_time_zero():
    assert calculate_integral_variance(0.05, 0.0) == 0
