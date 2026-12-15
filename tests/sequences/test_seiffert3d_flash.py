"""Tests for 3D Seiffert spiral FLASH sequence."""

from pathlib import Path
from typing import Any

import ismrmrd
import numpy as np
import pypulseq as pp
import pytest
from mrseq.sequences.seiffert3d_flash import main as create_seq
from mrseq.utils.seiffert_sampling import piecewise_linear_gradient_moment

DEFAULT_KWARGS: dict[str, Any] = {
    'n_readout': 32,
    'n_interleaves': 20,
    'readout_duration': 3e-3,
    'n_dummy_excitations': 0,
    'show_plots': False,
    'test_report': False,
    'timing_check': False,
}

EXPECTED_DUR = 0.89076  # defined 2026-12-15 (PyPulseq 1.5.0.post2)

REQUIRES_MAKE_ROTATION = pytest.mark.skipif(
    not hasattr(pp, 'make_rotation'), reason='PyPulseq version does not provide make_rotation (rotation extension)'
)


def test_default_seq_duration(system_defaults):
    """Test if default values result in expected sequence duration."""
    seq, _ = create_seq(system=system_defaults, **{**DEFAULT_KWARGS, 'n_interleaves': 200, 'n_dummy_excitations': 5})
    duration = seq.duration()[0]
    assert duration == pytest.approx(EXPECTED_DUR)


def test_seq_creation_error_on_short_te(system_defaults):
    """Test if error is raised on too short echo time."""
    with pytest.raises(ValueError):
        create_seq(system=system_defaults, te=1e-4, **DEFAULT_KWARGS)


def test_seq_creation_error_on_short_tr(system_defaults):
    """Test if error is raised on too short repetition time."""
    with pytest.raises(ValueError):
        create_seq(system=system_defaults, tr=1e-3, **DEFAULT_KWARGS)


def test_seq_predefined_echo_time(system_defaults):
    """Test sequence with predefined echo time."""
    seq, _ = create_seq(system=system_defaults, te=3e-3, **DEFAULT_KWARGS)
    assert seq


@pytest.mark.parametrize('excitation', ['block', 'slab'])
def test_seq_variants(system_defaults, excitation):
    """Test that all excitation variants build and pass timing check."""
    seq, _ = create_seq(
        system=system_defaults,
        excitation=excitation,
        **DEFAULT_KWARGS,
    )
    assert seq.check_timing()[0]

    n_adc_blocks = sum(1 for i in range(1, len(seq.block_durations) + 1) if seq.get_block(i).adc is not None)
    assert n_adc_blocks == DEFAULT_KWARGS['n_interleaves'] + 1  # interleaves + noise scan


@pytest.mark.parametrize('excitation', ['block', 'slab'])
@pytest.mark.parametrize(
    'use_rotation_extension',
    [False, pytest.param(True, marks=REQUIRES_MAKE_ROTATION)],
    ids=['numpy_rotation', 'rotation_extension'],
)
def test_seq_trajectory_matches_kspace(system_defaults, excitation, use_rotation_extension):
    """Test that the trajectory written to the header matches the pypulseq k-space calculation."""
    fov = 128e-3
    n_interleaves = DEFAULT_KWARGS['n_interleaves']

    seq, file_path = create_seq(
        system=system_defaults,
        excitation=excitation,
        fov=fov,
        use_rotation_extension=use_rotation_extension,
        v141_compatibility=not use_rotation_extension,
        **DEFAULT_KWARGS,
    )
    assert seq.check_timing()[0]

    k_adc = seq.calculate_kspace()[0]  # shape (3, n_adc_samples), first ADC is the noise scan
    n_samples = seq.get_block(2).adc.num_samples

    prot = ismrmrd.Dataset(Path(str(file_path) + '_header.h5'), 'w', create_if_needed=False)
    k_header_all = [
        prot.read_acquisition(interleaf_ + 1).traj / fov for interleaf_ in range(n_interleaves)
    ]  # acquisition 0 is the noise scan; trajectory is stored in units of 1 / fov
    prot.close()

    max_deviation = 0.0
    for interleaf_ in range(n_interleaves):
        k_header = k_header_all[interleaf_]
        k_pulseq = k_adc[:, (interleaf_ + 1) * n_samples : (interleaf_ + 2) * n_samples].T
        assert k_header.shape == k_pulseq.shape
        max_deviation = max(max_deviation, np.abs(k_header - k_pulseq).max())

    assert max_deviation < 0.05 / fov


@pytest.mark.parametrize('excitation', ['block', 'slab'])
@REQUIRES_MAKE_ROTATION
def test_seq_rotation_extension_equivalent(system_defaults, excitation):
    """Test that the rotation extension yields the same k-space and duration as explicit waveform rotation."""
    kwargs = {**DEFAULT_KWARGS, 'n_dummy_excitations': 5, 'v141_compatibility': False}
    seq_rot, _ = create_seq(system=system_defaults, excitation=excitation, use_rotation_extension=False, **kwargs)
    seq_ext, _ = create_seq(
        system=system_defaults,
        excitation=excitation,
        use_rotation_extension=True,
        **kwargs,
    )

    # the extension applies the rotation to the stored waveform numerically; differences are ~1e-6 absolute / 1e-3
    # relative, well below the trajectory check tolerance of 0.05 / fov
    np.testing.assert_allclose(seq_ext.calculate_kspace()[0], seq_rot.calculate_kspace()[0], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(seq_ext.duration()[0], seq_rot.duration()[0])
    assert seq_ext.check_timing()[0]
    # all dummy excitations reuse the rotation of interleaf 0
    assert len(seq_ext.rotation_library.data) == DEFAULT_KWARGS['n_interleaves']
    assert len(seq_rot.rotation_library.data) == 0
    # the base waveform shapes/gradients are stored only once with the extension
    assert len(seq_ext.shape_library.data) < len(seq_rot.shape_library.data)
    assert len(seq_ext.grad_library.data) < len(seq_rot.grad_library.data)


def test_seq_rotation_extension_v141_error(system_defaults):
    """Test that the rotation extension cannot be combined with Pulseq v1.4.1 compatibility."""
    with pytest.raises(ValueError):
        create_seq(system=system_defaults, use_rotation_extension=True, v141_compatibility=True, **DEFAULT_KWARGS)


@REQUIRES_MAKE_ROTATION
def test_seq_rotation_extension_seq_file(system_defaults, tmp_path, monkeypatch):
    """Test that the seq file declares the ROTATIONS extension and is smaller than the explicit version."""
    monkeypatch.chdir(tmp_path)
    _, file_rot = create_seq(
        system=system_defaults, use_rotation_extension=False, v141_compatibility=False, **DEFAULT_KWARGS
    )
    _, file_ext = create_seq(
        system=system_defaults, use_rotation_extension=True, v141_compatibility=False, **DEFAULT_KWARGS
    )
    seq_rot_file = Path(str(file_rot) + '.seq')
    seq_ext_file = Path(str(file_ext) + '.seq')
    assert 'extension ROTATIONS' in seq_ext_file.read_text()
    assert seq_ext_file.stat().st_size < seq_rot_file.stat().st_size


def test_seq_interleaf_endpoints(system_defaults):
    """Test that the first ADC sample is at the k-space center and the last at k_max."""
    fov = 128e-3
    n_readout = DEFAULT_KWARGS['n_readout']
    k_max = n_readout / (2 * fov)

    seq, _ = create_seq(system=system_defaults, fov=fov, **DEFAULT_KWARGS)
    k_adc = seq.calculate_kspace()[0]
    n_samples = seq.get_block(2).adc.num_samples
    k_first_interleaf = np.linalg.norm(k_adc[:, n_samples : 2 * n_samples], axis=0)

    assert k_first_interleaf[0] < 0.5 / fov
    assert np.abs(k_first_interleaf[-1] - k_max) < 1 / fov


def test_seq_estimated_n_interleaves(system_defaults):
    """Test that n_interleaves = None runs and yields more than one interleave."""
    seq, _ = create_seq(system=system_defaults, **{**DEFAULT_KWARGS, 'n_interleaves': None})
    assert seq.get_definition('NInterleaves') > 1


def test_seq_encoding_train_balanced(system_defaults):
    """Test that k-space is back at zero after the rewinder of each interleaf."""
    fov = 128e-3
    seq, _ = create_seq(system=system_defaults, excitation='block', fov=fov, **DEFAULT_KWARGS)

    # check the gradient moments of the readout blocks (readout + rewinder waveform)
    raster = seq.system.grad_raster_time
    n_interleaves = DEFAULT_KWARGS['n_interleaves']
    moments = []
    for i in range(1, len(seq.block_durations) + 1):
        block = seq.get_block(i)
        if block.gx is not None and block.gy is not None and block.gz is not None and block.adc is not None:
            waveform = np.stack((block.gx.waveform, block.gy.waveform, block.gz.waveform), axis=1)
            moment = piecewise_linear_gradient_moment(waveform, raster, np.array([len(waveform) * raster]))[0]
            moments.append(np.linalg.norm(moment))
    assert len(moments) >= n_interleaves
    np.testing.assert_array_less(np.array(moments), 0.05 / fov)
