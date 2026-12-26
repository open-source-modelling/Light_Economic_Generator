import math
import numpy as np

# Below this value of x = a t, the power series is used instead of the closed formula.
SERIES_LIMIT = 0.1

# Coefficients c_k = (-1)^k (2^(k+2) - 2) / (k+3)! of the power series g(x) = c_0 + c_1 x + ...
# Ten terms give full double precision for x < 0.1.
SERIES_COEFFICIENTS = [(-1)**k * (2**(k+2) - 2) / math.factorial(k+3) for k in range(10)]


def calculate_integral_variance(mean_reversion_rate: float, time):
    """
    Calculates the variance of the integral of the stochastic part of the short rate over
    [0, t], divided by sigma^2. It is used by the Hull-White and by the Vasicek model.

    What it is used for
        Both models split the short rate into a deterministic part and a stochastic part x:

            dx(t) = -a x(t) dt + sigma dW(t),   x(0) = 0

        where a is the mean reversion speed (called gamma in the Vasicek model). The discount
        factor depends on the integral of x, which is normally distributed with mean 0 and
        variance sigma^2 v(t). This function returns v(t). The models use it for:
         - the noise in the integral of x over one time step (both models, with t = dt),
         - the term -V(t)/2 = -sigma^2 v(t)/2 in the Hull-White discount factor, which makes
           the average discount factor equal to the input term structure.

    Derivation of the closed formula
        The solution of the equation for x is

            x(s) = sigma * integral over [0, s] of exp(-a (s-u)) dW(u).

        Integrating over s and swapping the order of integration gives

            integral of x over [0, t] = sigma * integral over [0, t] of B(t-u) dW(u),
            B(u) = (1 - exp(-a u)) / a.

        By the Ito isometry, the variance is the integral of the squared integrand:

            v(t) = integral over [0, t] of B(u)^2 du
                 = (t - 2 (1-exp(-a t))/a + (1-exp(-2 a t))/(2 a)) / a^2.

    Why the closed formula is not always used
        With x = a t (from here on, x is this number and not the stochastic part of the short
        rate), the same formula can be written as

            v(t) = t^3 g(x),   g(x) = (x - 2 (1-exp(-x)) + (1-exp(-2x))/2) / x^3.

        For small x, the three terms in the numerator are about as large as x, but their sum
        is only about x^3/3. The leading digits cancel and mostly the rounding error of the
        terms is left, which is then divided by the very small number x^3. For example, for
        a = 0.00001 and a time step of one month, the closed formula gives 0.106 instead of
        0.000193. The result can even be negative, which is impossible for a variance.

    The power series for small x
        Inserting the series exp(-x) = 1 - x + x^2/2 - x^3/6 + ... into the numerator gives

            x                  =    x
            -2 (1-exp(-x))     =  -2x + x^2 -   x^3/3 + ...
            (1-exp(-2x))/2     =    x - x^2 + 2 x^3/3 - ...
            sum                =               x^3/3 - x^4/4 + 7 x^5/60 - ...

        The terms in x and x^2 cancel exactly, so they never have to be calculated. Dividing
        by x^3 gives

            g(x) = 1/3 - x/4 + 7 x^2/60 - ... = sum over k >= 0 of c_k x^k,
            c_k = (-1)^k (2^(k+2) - 2) / (k+3)!

        In the limit a -> 0 (no mean reversion), g = 1/3 and v(t) = t^3/3, which is the
        variance of the integral of a Brownian motion.

    Which formula is used
         - x < 0.1: the first ten terms of the power series. The first omitted term is below
           1e-16, so the result has full double precision.
         - x >= 0.1: the closed formula, in which the cancellation is harmless. It is
           calculated with np.expm1(y) = exp(y) - 1, which is accurate for small y.
        The two formulas are mathematically identical, so there is no jump at x = 0.1.

    Args:
        mean_reversion_rate (float): mean reversion speed a. Must be positive.
        time (float or ndarray): length t of the time interval in years. Must not be negative.

    Returns:
        float or ndarray: the variance divided by sigma^2, v(t), with the shape of time.

    Example of use
        # Variance of the integral of x over one month, for a = 0.05 and sigma = 0.008
        variance = 0.008**2 * calculate_integral_variance(0.05, 1/12)

    For more information see P. Glasserman (2003), Monte Carlo Methods in Financial
    Engineering, Springer, section 3.3 "Gaussian Short Rate Models".
    """
    time = np.asarray(time, dtype=float)
    x = mean_reversion_rate * time
    is_small = x < SERIES_LIMIT
    x_closed = np.where(is_small, 1.0, x) # Avoids a division by zero where the series is used
    closed_formula = (x_closed + 2.0*np.expm1(-x_closed) - 0.5*np.expm1(-2.0*x_closed)) / x_closed**3
    series = np.polynomial.polynomial.polyval(np.where(is_small, x, 0.0), SERIES_COEFFICIENTS)
    return time**3 * np.where(is_small, series, closed_formula)
