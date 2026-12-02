"""Roots, quadrature, fixed-step ODE integration, and the 1D heat equation."""

import numpy as np
from ._validation import array, integer, positive


def bisection(f, a, b, tol=1e-10, max_iter=200):
    """Find a root of a continuous function on a sign-changing interval."""
    positive(tol, "tol")
    integer(max_iter, "max_iter")
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("need finite a < b")
    fa, fb = f(a), f(b)
    if not np.isfinite([fa, fb]).all():
        raise ValueError("function values must be finite")
    if fa == 0:
        return float(a)
    if fb == 0:
        return float(b)
    if np.signbit(fa) == np.signbit(fb):
        raise ValueError("root must be bracketed")
    for _ in range(max_iter):
        c = a + (b - a) / 2
        fc = f(c)
        if not np.isfinite(fc):
            raise ValueError("function values must be finite")
        if fc == 0 or (b - a) / 2 <= tol:
            return float(c)
        if np.signbit(fc) == np.signbit(fa):
            a, fa = c, fc
        else:
            b = c
    raise RuntimeError("bisection exhausted max_iter")


def integrate(f, a, b, n=100, method="simpson"):
    """Composite trapezoid or Simpson rule; n is the number of subintervals."""
    integer(n, "n")
    if not np.isfinite([a, b]).all():
        raise ValueError("bounds must be finite")
    if method not in {"trapezoid", "simpson"}:
        raise ValueError("unknown quadrature method")
    if method == "simpson" and n % 2:
        raise ValueError("Simpson requires even n")
    y = array([f(x) for x in np.linspace(a, b, n + 1)], 1)
    h = (b - a) / n
    if method == "trapezoid":
        return float(h * (0.5 * (y[0] + y[-1]) + y[1:-1].sum()))
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def solve_ode(f, y0, t, method="rk4"):
    """Integrate y'=f(t,y) on an increasing supplied grid; state is a 1D vector."""
    t, y0 = array(t, 1, "t"), array(y0, 1, "y0")
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t must strictly increase and contain at least two points")
    if method not in {"euler", "rk4"}:
        raise ValueError("unknown ODE method")
    y = np.empty((len(t), len(y0)))
    y[0] = y0

    def rhs(time, state):
        out = array(f(time, state), 1, "f(t,y)")
        if out.shape != y0.shape:
            raise ValueError("derivative shape must match y0")
        return out

    for i, h in enumerate(np.diff(t)):
        k1 = rhs(t[i], y[i])
        if method == "euler":
            y[i + 1] = y[i] + h * k1
        else:
            k2 = rhs(t[i] + h / 2, y[i] + h * k1 / 2)
            k3 = rhs(t[i] + h / 2, y[i] + h * k2 / 2)
            k4 = rhs(t[i + 1], y[i] + h * k3)
            y[i + 1] = y[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if not np.isfinite(y).all():
        raise FloatingPointError("ODE solution became nonfinite")
    return y


def heat_1d(u0, dx, dt, steps, diffusivity=1.0):
    """Explicit FTCS heat solver with fixed zero Dirichlet endpoints."""
    u0 = array(u0, 1)
    for name, value in [("dx", dx), ("dt", dt), ("diffusivity", diffusivity)]:
        positive(value, name)
    integer(steps, "steps", minimum=0)
    if len(u0) < 3 or not np.allclose(u0[[0, -1]], 0):
        raise ValueError("need >=3 grid points with zero endpoints")
    ratio = diffusivity * dt / dx**2
    if ratio > 0.5:
        raise ValueError("unstable step: diffusivity*dt/dx^2 must be <= 0.5")
    u = np.zeros((steps + 1, len(u0)))
    u[0] = u0
    u[0, [0, -1]] = 0
    for i in range(steps):
        u[i + 1, 1:-1] = u[i, 1:-1] + ratio * (u[i, 2:] - 2 * u[i, 1:-1] + u[i, :-2])
    return u
