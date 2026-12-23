"""SEIR model and least-squares fitting.

Compartments are in "reported-case units": N is the effective population that
produced reported cases, not Kenya's total population.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

LATENT_DAYS = 4.0
INFECTIOUS_DAYS = 6.0


def simulate(beta, n_eff, i0, days, reduction=0.0, start=None, vacc_rate=0.0):
    """Return daily new infectious cases for `days` days.

    From day `start`, transmission is cut by `reduction` (0-1) and a fraction
    `vacc_rate` of the remaining susceptibles is immunised each day.
    """
    sigma, gamma = 1 / LATENT_DAYS, 1 / INFECTIOUS_DAYS
    start = days if start is None else start

    def rhs(t, y):
        s, e, i, _ = y
        active = t >= start
        b = beta * (1 - reduction) if active else beta
        v = vacc_rate * s if active else 0.0
        inf = b * s * i / n_eff
        return [-inf - v, inf - sigma * e, sigma * e - gamma * i, sigma * e]

    e0 = i0 * LATENT_DAYS / INFECTIOUS_DAYS
    y0 = [n_eff - e0 - i0, e0, i0, 0.0]
    sol = solve_ivp(rhs, (0, days), y0, t_eval=np.arange(days + 1), max_step=1.0, rtol=1e-6)
    return np.diff(sol.y[3])


def fit(cases):
    """Fit beta, effective population and initial infectious to daily cases."""
    cases = np.asarray(cases, dtype=float)
    total = cases.sum()

    def residuals(p):
        beta, log_n, log_i = p
        model = simulate(beta, np.exp(log_n), np.exp(log_i), len(cases))
        return np.sqrt(np.clip(model, 0, None)) - np.sqrt(cases)

    lower = [0.17, np.log(total), np.log(1)]
    upper = [1.5, np.log(total * 20), np.log(total)]
    guess = [0.3, np.log(total * 3), np.log(max(cases[0] * INFECTIOUS_DAYS, 2))]
    res = least_squares(residuals, np.clip(guess, lower, upper), bounds=(lower, upper))
    beta, log_n, log_i = res.x
    return beta, float(np.exp(log_n)), float(np.exp(log_i))
