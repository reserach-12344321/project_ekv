"""A3, A4, A5, A6 through the Python bindings, with SciPy as the oracle."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from project_ekv.ode import Status, integrate


def oscillator(t, y):
    return np.array([y[1], -y[0]])


def lotka_volterra(t, y):
    return np.array([1.1 * y[0] - 0.4 * y[0] * y[1], 0.1 * y[0] * y[1] - 0.4 * y[1]])


def brusselator(t, y):
    a, b = 1.0, 3.0
    return np.array([a + y[0] ** 2 * y[1] - (b + 1) * y[0], b * y[0] - y[0] ** 2 * y[1]])


PROBLEMS = [
    (oscillator, [1.0, 0.0], 20.0),
    (lotka_volterra, [10.0, 5.0], 30.0),
    (brusselator, [1.5, 3.0], 20.0),
]


@pytest.mark.parametrize("f,y0,t1", PROBLEMS)
@pytest.mark.parametrize("rtol", [1e-4, 1e-7, 1e-10])
def test_A3_agreement_with_scipy(f, y0, t1, rtol):
    ts = np.linspace(0, t1, 41)
    ref = solve_ivp(f, (0, t1), y0, method="DOP853", rtol=1e-12, atol=1e-14, t_eval=ts)
    res = integrate(f, 0.0, t1, y0, ts, rtol=rtol, atol=rtol * 1e-2)
    assert res.ok
    scale = np.max(np.abs(ref.y))
    assert np.max(np.abs(res.ys.T - ref.y)) / scale < 50 * rtol
    assert np.allclose(res.y_final, ref.y[:, -1], rtol=50 * rtol, atol=50 * rtol * scale)


def test_A3_energy_conservation_bounded():
    res = integrate(oscillator, 0.0, 200.0, [1.0, 0.0], np.linspace(0, 200, 201), rtol=1e-9, atol=1e-12)
    energy = res.ys[:, 0] ** 2 + res.ys[:, 1] ** 2
    assert np.max(np.abs(energy - 1.0)) < 1e-6


def test_A4_save_times_and_validation():
    res = integrate(oscillator, 0.0, 6.0, [1.0, 0.0], [0.0, 6.0], rtol=1e-10, atol=1e-12)
    assert res.ys.shape == (2, 2) and res.ys[0, 0] == 1.0 and abs(res.ys[1, 0] - np.cos(6.0)) < 1e-8
    res = integrate(oscillator, 0.0, 6.0, [1.0, 0.0], None)
    assert res.ys.shape == (0, 2)
    with pytest.raises(ValueError):
        integrate(oscillator, 0.0, 6.0, [1.0, 0.0], [3.0, 1.0])
    with pytest.raises(ValueError):
        integrate(oscillator, 0.0, 6.0, [1.0, 0.0], [7.0])
    with pytest.raises(ValueError):
        integrate(oscillator, 1.0, 0.0, [1.0, 0.0])


def test_A5_statuses():
    res = integrate(oscillator, 0.0, 100.0, [1.0, 0.0], max_steps=3)
    assert res.status == Status.max_steps and not res.ok and 0 < res.t_reached < 100
    res = integrate(lambda t, y: np.array([np.nan]), 0.0, 1.0, [1.0])
    assert res.status == Status.non_finite


def test_A6_float32():
    ts = np.linspace(0, 10, 11)
    r64 = integrate(oscillator, 0.0, 10.0, [1.0, 0.0], ts, rtol=1e-4, atol=1e-6)
    r32 = integrate(oscillator, 0.0, 10.0, [1.0, 0.0], ts, rtol=1e-4, atol=1e-6, dtype=np.float32)
    assert r32.ok and r32.ys.dtype == np.float32
    assert np.max(np.abs(r32.ys - r64.ys)) < 1e-3
    # asking float32 for more than it can give must terminate with an honest status
    tight = integrate(oscillator, 0.0, 10.0, [1.0, 0.0], ts, rtol=1e-10, atol=1e-12, dtype=np.float32, max_steps=200_000)
    assert tight.status in (Status.ok, Status.step_underflow, Status.max_steps)


def robertson(t, y):
    return np.array([-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                     3e7 * y[1] ** 2])


def robertson_jac(t, y):
    return np.array([[-0.04, 1e4 * y[2], 1e4 * y[1]],
                     [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]],
                     [0.0, 6e7 * y[1], 0.0]])


def test_rodas4_robertson_against_scipy_radau():
    ts = np.logspace(-2, 4, 13)
    ref = solve_ivp(robertson, (0, 1e4), [1.0, 0.0, 0.0], method="Radau", jac=robertson_jac, rtol=1e-11, atol=1e-14,
                    t_eval=ts)
    res = integrate(robertson, 0.0, 1e4, [1.0, 0.0, 0.0], ts, solver="rodas4", jac=robertson_jac, rtol=1e-8, atol=1e-11)
    assert res.ok and res.steps < 1000
    assert np.max(np.abs(res.ys.T - ref.y) / (np.abs(ref.y) + 1e-8)) < 1e-4
    with pytest.raises(ValueError, match="jac"):
        integrate(robertson, 0.0, 1.0, [1.0, 0.0, 0.0], solver="rodas4")


def lotka_jac(t, y):
    return np.array([[1.1 - 0.4 * y[1], -0.4 * y[0]], [0.1 * y[1], 0.1 * y[0] - 0.4]])


def test_rodas4_nonstiff_agreement_with_scipy():
    t1 = 30.0
    ts = np.linspace(0, t1, 31)
    ref = solve_ivp(lotka_volterra, (0, t1), [10.0, 5.0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=ts)
    res = integrate(lotka_volterra, 0.0, t1, [10.0, 5.0], ts, solver="rodas4", jac=lotka_jac, rtol=1e-8, atol=1e-10)
    assert res.ok
    assert np.max(np.abs(res.ys.T - ref.y)) / np.max(np.abs(ref.y)) < 1e-6
