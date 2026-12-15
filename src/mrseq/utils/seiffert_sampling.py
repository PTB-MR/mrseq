"""Seiffert spiral trajectory calculation for 3D non-Cartesian sampling."""

import functools

import numpy as np
import scipy.special

from mrseq.utils.constants import GOLDEN_ANGLE_FULL_CIRCLE
from mrseq.utils.radial_sampling import radial_3d_spoke_directions
from mrseq.utils.radial_sampling import rotation_matrix_to_direction


def seiffert_spiral_curve(s: np.ndarray, m: float) -> np.ndarray:
    """Evaluate Seiffert's spiral on the unit sphere, parameterized by arc length.

    Parameters
    ----------
    s
        Arc length parameter values.
    m
        Modulus of the Jacobi elliptic functions, must be in the open interval (0, 1). Small values give nearly
        planar spirals, values close to 1 give nearly spherical coverage with many turns.

    Returns
    -------
    curve
        Curve points of shape (len(s), 3) on the unit sphere. The curve starts at (0, 0, 1) for s = 0.
    """
    if not 0 < m < 1:
        raise ValueError(f'Modulus m must be in the open interval (0, 1). Current value is {m}.')
    s = np.asarray(s, dtype=np.float64)
    sn, cn, _, _ = scipy.special.ellipj(s, m)
    sm = np.sqrt(m)
    return np.stack((sn * np.cos(sm * s), sn * np.sin(sm * s), cn), axis=-1)


def seiffert_rotation_matrices(n_interleaves: int) -> np.ndarray:
    """Calculate rotation matrices for the interleaves of a Seiffert spiral trajectory.

    The start direction (+z axis of the base curve) of interleaf i is rotated onto the i-th 3D golden means half-spoke
    direction, with an additional golden angle twist about the start direction.

    Parameters
    ----------
    n_interleaves
        Number of interleaves.

    Returns
    -------
    rotation_matrices
        Rotation matrices of shape (n_interleaves, 3, 3) with determinant +1. Usage: k_i = k_base @ R_i.T
    """
    directions = radial_3d_spoke_directions(n_interleaves, spoke_type='half', distribution='golden')
    # cyclic permutation mapping z -> x, x -> y, y -> z, so that R @ P maps the +z axis onto the spoke direction
    permutation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rotations = np.zeros((n_interleaves, 3, 3))
    for i in range(n_interleaves):
        angle = i * GOLDEN_ANGLE_FULL_CIRCLE
        rz = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rotations[i] = rotation_matrix_to_direction(directions[i]) @ permutation @ rz
    return rotations


def time_optimal_parameterization(curve: np.ndarray, max_grad: float, max_slew: float) -> np.ndarray:
    """Calculate a time-optimal parameterization of a k-space curve under gradient and slew rate constraints.

    Lustig-style time optimization on the squared velocity u = v^2, rotationally invariant (vector norm constraints).
    The curve starts at rest and the end velocity is free.

    Parameters
    ----------
    curve
        k-space curve of shape (N, 3) in 1/m, sampled densely enough that the piecewise linear segments approximate
        the curve well.
    max_grad
        Maximum gradient amplitude (in Hz/m), constraining the velocity |dk/dt|.
    max_slew
        Maximum slew rate (in Hz/m/s), constraining the acceleration |d^2k/dt^2|.

    Returns
    -------
    times
        Time (in seconds) at which each node of the curve is reached, shape (N,).
    """
    curve = np.asarray(curve, dtype=np.float64)
    n_points = len(curve)
    diffs = np.diff(curve, axis=0)
    seg = np.linalg.norm(diffs, axis=1)  # segment lengths, N - 1
    tangents = diffs / seg[:, None]  # unit tangents per segment, N - 1

    # curvature at interior nodes, end nodes copy their neighbor
    kappa = np.zeros(n_points)
    if n_points > 2:
        tangent_diff = np.linalg.norm(np.diff(tangents, axis=0), axis=1)  # N - 2
        seg_mean = 0.5 * (seg[1:] + seg[:-1])  # N - 2
        kappa[1:-1] = tangent_diff / seg_mean
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]

    with np.errstate(divide='ignore'):
        slew_lim = np.where(kappa > 0, max_slew / kappa, np.inf)
    u_lim = np.minimum(max_grad**2, slew_lim)

    u_lim_list = u_lim.tolist()
    seg_list = seg.tolist()
    kappa_list = kappa.tolist()
    slew2 = float(max_slew**2)

    # forward pass: start at rest, accelerate as much as the slew rate allows
    u_fwd = [0.0] * n_points
    for j in range(n_points - 1):
        u_j = u_fwd[j]
        acc = float(np.sqrt(max(slew2 - kappa_list[j] ** 2 * u_j * u_j, 0.0)))
        u_fwd[j + 1] = min(u_lim_list[j + 1], u_j + 2.0 * seg_list[j] * acc)

    # backward pass: free end velocity, deceleration limited by the slew rate
    u_bwd = [0.0] * n_points
    u_bwd[-1] = u_lim_list[-1]
    for j in range(n_points - 2, -1, -1):
        u_next = u_bwd[j + 1]
        acc = float(np.sqrt(max(slew2 - kappa_list[j + 1] ** 2 * u_next * u_next, 0.0)))
        u_bwd[j] = min(u_lim_list[j], u_next + 2.0 * seg_list[j] * acc)

    u = np.minimum(u_fwd, u_bwd)
    v = np.sqrt(u)
    dt = 2.0 * seg / (v[:-1] + v[1:])
    return np.concatenate(([0.0], np.cumsum(dt)))


def piecewise_linear_gradient_moment(waveform: np.ndarray, raster_time: float, times: np.ndarray) -> np.ndarray:
    """Calculate the exact integral of a piecewise linear gradient waveform.

    The waveform samples are given at raster centers (i + 0.5) * raster_time and linearly interpolated, with edge
    values of 0 at t = 0 and t = N * raster_time (Pulseq arbitrary gradient convention with first = last = 0).

    Parameters
    ----------
    waveform
        Gradient waveform of shape (N, 3) in Hz/m.
    raster_time
        Gradient raster time (in seconds).
    times
        Time points (in seconds) at which to evaluate the accumulated moment. Values outside the waveform are
        clamped.

    Returns
    -------
    moment
        Accumulated gradient moment (in 1/m) at each time point, shape (len(times), 3).
    """
    waveform = np.asarray(waveform, dtype=np.float64)
    n_samples = len(waveform)
    times = np.asarray(times, dtype=np.float64)

    # nodes of the piecewise linear function: edge at 0, samples at centers, edge at N * raster_time
    t_nodes = np.concatenate(([0.0], (np.arange(n_samples) + 0.5) * raster_time, [n_samples * raster_time]))
    v_nodes = np.concatenate((np.zeros((1, 3)), waveform, np.zeros((1, 3))), axis=0)

    # exact integral at the nodes
    dt_nodes = np.diff(t_nodes)
    area_nodes = np.zeros((len(t_nodes), 3))
    area_nodes[1:] = np.cumsum(0.5 * (v_nodes[:-1] + v_nodes[1:]) * dt_nodes[:, None], axis=0)

    # interpolate the integral within each segment (quadratic in time)
    times = np.clip(times, 0.0, n_samples * raster_time)
    idx = np.clip(np.searchsorted(t_nodes, times, side='right') - 1, 0, len(t_nodes) - 2)
    t0 = t_nodes[idx]
    t1 = t_nodes[idx + 1]
    v0 = v_nodes[idx]
    v1 = v_nodes[idx + 1]
    dtau = (times - t0)[:, None]
    slope = (v1 - v0) / (t1 - t0)[:, None]
    return area_nodes[idx] + v0 * dtau + 0.5 * slope * dtau**2


def _evaluate_readout_waveform(
    curve: np.ndarray,
    times: np.ndarray,
    max_grad: float,
    max_slew: float,
    raster_time: float,
) -> tuple[np.ndarray, int]:
    """Discretize a time-parameterized curve on the gradient raster with as few samples as possible.

    Returns the gradient waveform samples at raster centers and the number of samples. The waveform duration is
    stretched to an integer number of raster periods; the number of samples is increased until the discretized
    waveform satisfies the gradient and slew rate constraints (including the step from 0 to the first sample).
    """
    n = int(np.ceil(times[-1] / raster_time))
    while True:
        stretched = times * (n * raster_time / times[-1])
        edge_times = np.arange(n + 1) * raster_time
        k_edges = np.stack([np.interp(edge_times, stretched, curve[:, c]) for c in range(3)], axis=1)
        grad = np.diff(k_edges, axis=0) / raster_time

        grad_norm = np.linalg.norm(grad, axis=1).max()
        slew_steps = np.linalg.norm(np.diff(grad, axis=0), axis=1) / raster_time
        slew_norm = max(np.linalg.norm(grad[0]) / (raster_time / 2), slew_steps.max() if len(slew_steps) else 0.0)
        if grad_norm <= max_grad and slew_norm <= max_slew:
            return grad, n
        n += 1


def _design_readout(
    s_max: float,
    k_max: float,
    modulus: float,
    radial_exponent: float,
    max_grad: float,
    max_slew: float,
    raster_time: float,
    n_curve: int,
) -> tuple[np.ndarray, int]:
    """Design the discretized readout gradient waveform for a given Seiffert curve length s_max."""
    q = np.linspace(0.0, 1.0, n_curve)
    radius = k_max * q
    s = s_max * q ** (1.0 / radial_exponent)
    curve = radius[:, None] * seiffert_spiral_curve(s, modulus)
    times = time_optimal_parameterization(curve, max_grad, max_slew)
    return _evaluate_readout_waveform(curve, times, max_grad, max_slew, raster_time)


def _design_rewinder(
    grad_readout: np.ndarray,
    max_grad: float,
    max_slew: float,
    raster_time: float,
) -> np.ndarray:
    """Design a rewinder that brings the gradient to zero and nulls the total gradient moment.

    Consists of a linear ramp of the last readout gradient vector to zero along its own direction, followed by a
    trapezoid or triangle lobe along the direction that cancels the remaining moment.
    """
    g_last = grad_readout[-1]
    norm_last = float(np.linalg.norm(g_last))

    # (a) linear ramp of the last readout gradient vector to zero along its own direction
    n_ramp = max(int(np.ceil(norm_last / (max_slew * raster_time))), 1)
    ramp = g_last[None, :] * (1.0 - np.arange(1, n_ramp + 1) / n_ramp)[:, None]

    # remaining moment after the readout and ramp; the last ramp sample is exactly zero, so evaluating the moment of
    # this part as a standalone waveform is exact within the concatenated waveform
    prefix = np.concatenate((grad_readout, ramp), axis=0)
    moment_prefix = piecewise_linear_gradient_moment(prefix, raster_time, np.array([len(prefix) * raster_time]))[0]
    norm_moment = float(np.linalg.norm(moment_prefix))

    if norm_moment < 1e-12:
        return ramp.copy()

    # (b) trapezoid/triangle lobe along the direction that cancels the remaining moment
    direction = -moment_prefix / norm_moment
    amplitude = 0.95 * max_grad
    if norm_moment <= amplitude**2 / max_slew:
        # triangle: amplitude below max_grad
        amplitude = float(np.sqrt(norm_moment * max_slew)) / 0.95
        rise_time = amplitude / max_slew
        flat_time = 0.0
    else:
        rise_time = amplitude / max_slew
        flat_time = norm_moment / amplitude - rise_time

    n_rise = max(int(np.ceil(rise_time / raster_time)), 1)
    n_flat = max(int(np.ceil(flat_time / raster_time)), 0)

    for _ in range(200):
        # unit amplitude trapezoid shape evaluated at raster centers, starting and ending at zero
        n_lobe = 2 * n_rise + n_flat
        centers = (np.arange(n_lobe) + 0.5) * raster_time
        t_rise = n_rise * raster_time
        t_flat_end = t_rise + n_flat * raster_time
        t_end = (2 * n_rise + n_flat) * raster_time
        shape = np.where(
            centers < t_rise,
            centers / t_rise,
            np.where(centers < t_flat_end, 1.0, np.maximum((t_end - centers) / t_rise, 0.0)),
        )
        lobe_unit = shape[:, None] * direction[None, :]

        # the moment is exactly linear in the scaling: solve for zero total moment of the concatenated waveform
        full_unit = np.concatenate((grad_readout, ramp, lobe_unit), axis=0)
        moment_unit = piecewise_linear_gradient_moment(
            full_unit, raster_time, np.array([len(full_unit) * raster_time])
        )[0]
        delta = float(np.dot(moment_unit - moment_prefix, direction))
        if delta <= 0:
            n_flat += 1
            continue
        scale = norm_moment / delta

        lobe = lobe_unit * scale
        grad_rewinder = np.concatenate((ramp, lobe), axis=0)

        # verify gradient and slew rate constraints of the full concatenated waveform
        full = np.concatenate((grad_readout, grad_rewinder), axis=0)
        if np.linalg.norm(full, axis=1).max() > max_grad * (1 + 1e-9):
            n_flat += 1
            continue
        slew = np.linalg.norm(np.diff(full, axis=0), axis=1) / raster_time
        slew_first = np.linalg.norm(full[0]) / (raster_time / 2)
        slew_last = np.linalg.norm(full[-1]) / (raster_time / 2)
        if max(slew.max(initial=0.0), slew_first, slew_last) > max_slew * (1 + 1e-9):
            n_flat += 1
            continue
        return grad_rewinder

    raise RuntimeError('Rewinder design did not converge.')


@functools.lru_cache(maxsize=32)
def _seiffert_spiral_interleaf_cached(
    fov: float,
    n_readout: int,
    readout_duration: float,
    max_grad: float,
    max_slew: float,
    raster_time: float,
    modulus: float,
    radial_exponent: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Implement seiffert_spiral_interleaf with caching, returning read-only arrays."""
    k_max = n_readout / (2 * fov)
    n_max = int(np.round(readout_duration / raster_time))

    # lower bracket: nearly straight spoke; if even this does not fit, the readout duration is too short
    s_min = 1e-6
    grad_min, n_low = _design_readout(s_min, k_max, modulus, radial_exponent, max_grad, max_slew, raster_time, 2000)
    del grad_min
    if n_low > n_max:
        min_duration = n_low * raster_time
        raise ValueError(
            f'The readout duration is too short to reach k_max. Minimum duration is approximately '
            f'{min_duration * 1000:.3f} ms. Current value is {readout_duration * 1000:.3f} ms.'
        )

    # upper bracket: double s_max until the readout no longer fits
    lo = s_min
    hi = 1.0
    for _ in range(60):
        _, n_hi = _design_readout(hi, k_max, modulus, radial_exponent, max_grad, max_slew, raster_time, 2000)
        if n_hi > n_max:
            break
        lo = hi
        hi *= 2.0
    else:
        raise RuntimeError('Could not bracket the maximum Seiffert curve length.')

    # bisection for the largest s_max that fits into the readout duration
    while (hi - lo) / hi > 1e-3:
        mid = 0.5 * (lo + hi)
        _, n_mid = _design_readout(mid, k_max, modulus, radial_exponent, max_grad, max_slew, raster_time, 2000)
        if n_mid <= n_max:
            lo = mid
        else:
            hi = mid

    # final design on a fine grid
    grad_readout, _ = _design_readout(lo, k_max, modulus, radial_exponent, max_grad, max_slew, raster_time, 20000)
    grad_rewinder = _design_rewinder(grad_readout, max_grad, max_slew, raster_time)

    result_gro = np.array(grad_readout)
    result_grew = np.array(grad_rewinder)
    result_gro.setflags(write=False)
    result_grew.setflags(write=False)
    return result_gro, result_grew, lo


def seiffert_spiral_interleaf(
    fov: float,
    n_readout: int,
    readout_duration: float,
    max_grad: float,
    max_slew: float,
    raster_time: float,
    modulus: float = 0.5,
    radial_exponent: float = 1 / 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Design a time-optimal Seiffert spiral interleaf gradient waveform.

    The spiral starts at the k-space center heading along +z and reaches k_max = n_readout / (2 * fov) at the end of
    the readout. A rewinder is appended which brings the gradient back to zero and nulls the total gradient moment.

    Parameters
    ----------
    fov
        Isotropic field of view (in meters).
    n_readout
        Number of frequency encoding steps, defining k_max = n_readout / (2 * fov).
    readout_duration
        Maximum duration of the readout part of the waveform (in seconds).
    max_grad
        Maximum gradient amplitude, vector norm constraint (in Hz/m).
    max_slew
        Maximum slew rate, vector norm constraint (in Hz/m/s).
    raster_time
        Gradient raster time (in seconds).
    modulus
        Modulus of the Jacobi elliptic functions of the Seiffert spiral, in the open interval (0, 1).
    radial_exponent
        Exponent of the radial density function, in (0, 1]. The radius evolves as r = k_max * (s / s_max)^exponent
        with the unit sphere arc length parameter s.

    Returns
    -------
    grad_readout
        Readout gradient waveform of shape (n, 3) in Hz/m, samples at raster centers.
    grad_rewinder
        Rewinder gradient waveform of shape (n_rew, 3) in Hz/m, samples at raster centers.
    s_max
        Arc length of the underlying Seiffert spiral on the unit sphere.
    """
    if not 0 < radial_exponent <= 1:
        raise ValueError(f'Radial exponent must be in (0, 1]. Current value is {radial_exponent}.')
    grad_readout, grad_rewinder, s_max = _seiffert_spiral_interleaf_cached(
        float(fov),
        int(n_readout),
        float(readout_duration),
        float(max_grad),
        float(max_slew),
        float(raster_time),
        float(modulus),
        float(radial_exponent),
    )
    return grad_readout.copy(), grad_rewinder.copy(), s_max
