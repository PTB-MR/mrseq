"""Tests for Seiffert spiral sampling."""

import numpy as np
import pytest
from mrseq.utils import sys_defaults
from mrseq.utils.radial_sampling import radial_3d_spoke_directions
from mrseq.utils.seiffert_sampling import piecewise_linear_gradient_moment
from mrseq.utils.seiffert_sampling import seiffert_rotation_matrices
from mrseq.utils.seiffert_sampling import seiffert_spiral_curve
from mrseq.utils.seiffert_sampling import seiffert_spiral_interleaf
from mrseq.utils.seiffert_sampling import time_optimal_parameterization

MAX_GRAD = 0.9 * sys_defaults.max_grad  # Hz/m
MAX_SLEW = 0.9 * sys_defaults.max_slew  # Hz/m/s
RASTER = 1e-5  # s


def test_seiffert_spiral_curve_unit_norm():
    """Test that the Seiffert spiral lies on the unit sphere."""
    s = np.linspace(0, 20, 2000)
    curve = seiffert_spiral_curve(s, 0.5)
    np.testing.assert_allclose(np.linalg.norm(curve, axis=-1), 1.0, atol=1e-12)


def test_seiffert_spiral_curve_arc_length_parameterization():
    """Test that the curve is parameterized by arc length."""
    s = np.linspace(0.1, 20, 5000)
    curve = seiffert_spiral_curve(s, 0.3)
    derivative = np.diff(curve, axis=0) / np.diff(s)[:, None]
    np.testing.assert_allclose(np.linalg.norm(derivative, axis=-1), 1.0, atol=1e-5)


def test_seiffert_spiral_curve_start():
    """Test that the curve starts at (0, 0, 1)."""
    np.testing.assert_allclose(seiffert_spiral_curve(np.array([0.0]), 0.5)[0], [0, 0, 1], atol=1e-12)


@pytest.mark.parametrize('m', [0.0, -0.5, 1.0, 1.5])
def test_seiffert_spiral_curve_modulus_error(m):
    """Test error for modulus outside (0, 1)."""
    with pytest.raises(ValueError):
        seiffert_spiral_curve(np.array([0.0]), m)


def test_seiffert_rotation_matrices():
    """Test orthonormality, determinant and mapping of the +z axis onto the spoke directions."""
    n_interleaves = 30
    rotations = seiffert_rotation_matrices(n_interleaves)
    directions = radial_3d_spoke_directions(n_interleaves, spoke_type='half', distribution='golden')
    assert rotations.shape == (n_interleaves, 3, 3)
    for i in range(n_interleaves):
        np.testing.assert_allclose(rotations[i].T @ rotations[i], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotations[i]), 1.0, atol=1e-12)
        np.testing.assert_allclose(rotations[i] @ [0, 0, 1], directions[i], atol=1e-12)


def test_time_optimal_parameterization_straight_line():
    """Test that the total time on a straight line matches the analytic bang-coast solution."""
    length = 200.0  # 1/m
    curve = np.zeros((2000, 3))
    curve[:, 2] = np.linspace(0, length, 2000)
    times = time_optimal_parameterization(curve, MAX_GRAD, MAX_SLEW)

    # accelerate at max_slew to max_grad, then coast at max_grad
    t_ramp = MAX_GRAD / MAX_SLEW
    k_ramp = MAX_GRAD**2 / (2 * MAX_SLEW)
    t_analytic = t_ramp + (length - k_ramp) / MAX_GRAD
    assert times[-1] == pytest.approx(t_analytic, rel=0.01)


def test_time_optimal_parameterization_circle():
    """Test that the speed on a circle is limited by the centripetal slew rate constraint."""
    radius = 30.0  # 1/m, chosen so that sqrt(max_slew * radius) < max_grad
    assert np.sqrt(MAX_SLEW * radius) < MAX_GRAD
    n_turns = 5
    phi = np.linspace(0, 2 * np.pi * n_turns, 20000)
    curve = radius * np.stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)), axis=-1)
    times = time_optimal_parameterization(curve, MAX_GRAD, MAX_SLEW)

    v_max = np.sqrt(MAX_SLEW * radius)
    dt = np.diff(times)
    speed = np.linalg.norm(np.diff(curve, axis=0), axis=1) / dt
    assert speed.max() <= v_max * 1.01
    # after the initial acceleration, the speed approaches the steady-state limit
    assert speed[-100:].mean() == pytest.approx(v_max, rel=0.01)


def test_piecewise_linear_gradient_moment():
    """Test against brute-force fine numerical integration of the piecewise linear waveform."""
    rng = np.random.default_rng(42)
    waveform = rng.normal(size=(50, 3)) * 1e5
    raster = 1e-5

    # build the piecewise linear waveform on a fine time grid
    t_nodes = np.concatenate(([0.0], (np.arange(50) + 0.5) * raster, [50 * raster]))
    t_fine = np.linspace(0, 50 * raster, 200001)
    times = np.linspace(0, 50 * raster, 137)
    moment = piecewise_linear_gradient_moment(waveform, raster, times)
    for c in range(3):
        v_nodes = np.concatenate(([0.0], waveform[:, c], [0.0]))
        v_fine = np.interp(t_fine, t_nodes, v_nodes)
        integral_fine = np.concatenate(([0.0], np.cumsum(0.5 * (v_fine[:-1] + v_fine[1:]) * np.diff(t_fine))))
        reference = np.interp(times, t_fine, integral_fine)
        np.testing.assert_allclose(moment[:, c], reference, atol=1e-6)


def _slew_norms(waveform: np.ndarray, raster: float) -> np.ndarray:
    """Slew rate norms of a waveform, including the first and last half-raster steps."""
    slew = np.linalg.norm(np.diff(waveform, axis=0), axis=1) / raster
    first = np.linalg.norm(waveform[0]) / (raster / 2)
    last = np.linalg.norm(waveform[-1]) / (raster / 2)
    return np.concatenate(([first], slew, [last]))


def test_seiffert_spiral_interleaf():
    """Test gradient and slew constraints, moment nulling and k_max of the interleaf waveform."""
    fov = 0.128
    n_readout = 32
    readout_duration = 3e-3
    k_max = n_readout / (2 * fov)

    grad_readout, grad_rewinder, s_max = seiffert_spiral_interleaf(
        fov, n_readout, readout_duration, MAX_GRAD, MAX_SLEW, RASTER
    )
    assert s_max > 0
    waveform = np.concatenate((grad_readout, grad_rewinder), axis=0)

    # vector norm constraints, including first/last half-raster steps and the readout/rewinder junction
    assert np.linalg.norm(waveform, axis=1).max() <= MAX_GRAD * (1 + 1e-6)
    assert _slew_norms(waveform, RASTER).max() <= MAX_SLEW * (1 + 1e-6)

    # the total moment is zero
    moment = piecewise_linear_gradient_moment(waveform, RASTER, np.array([len(waveform) * RASTER]))[0]
    assert np.linalg.norm(moment) < 1e-6 * k_max

    # k at the end of the readout is at k_max
    moment_end = piecewise_linear_gradient_moment(waveform, RASTER, np.array([len(grad_readout) * RASTER]))[0]
    assert np.linalg.norm(moment_end) == pytest.approx(k_max, rel=1e-3)

    # the readout fits into the readout duration
    assert len(grad_readout) * RASTER <= readout_duration


def test_seiffert_spiral_interleaf_longer_duration_larger_s_max():
    """Test that a longer readout duration yields a larger Seiffert curve length."""
    _, _, s_max_short = seiffert_spiral_interleaf(0.128, 32, 3e-3, MAX_GRAD, MAX_SLEW, RASTER)
    _, _, s_max_long = seiffert_spiral_interleaf(0.128, 32, 6e-3, MAX_GRAD, MAX_SLEW, RASTER)
    assert s_max_long > s_max_short


def test_seiffert_spiral_interleaf_too_short_duration():
    """Test error for a readout duration too short to reach k_max."""
    with pytest.raises(ValueError, match='too short'):
        seiffert_spiral_interleaf(0.128, 32, 0.1e-3, MAX_GRAD, MAX_SLEW, RASTER)


def test_seiffert_spiral_interleaf_radial_exponent_error():
    """Test error for invalid radial exponent."""
    with pytest.raises(ValueError):
        seiffert_spiral_interleaf(0.128, 32, 3e-3, MAX_GRAD, MAX_SLEW, RASTER, radial_exponent=0.0)
    with pytest.raises(ValueError):
        seiffert_spiral_interleaf(0.128, 32, 3e-3, MAX_GRAD, MAX_SLEW, RASTER, radial_exponent=1.5)
