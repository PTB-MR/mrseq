"""Tests for 3D radial (kooshball) FLASH sequence."""

from pathlib import Path
from typing import Any

import ismrmrd
import numpy as np
import pypulseq as pp
import pytest
from mrseq.sequences.radial3d_flash import main as create_seq

DEFAULT_KWARGS: dict[str, Any] = {
    'n_readout': 32,
    'n_spokes': 20,
    'n_dummy_excitations': 0,
    'show_plots': False,
    'test_report': False,
    'timing_check': False,
}

EXPECTED_DUR = 0.97108  # defined 2026-11-25 (PyPulseq 1.5.0.post2)

REQUIRES_MAKE_ROTATION = pytest.mark.skipif(
    not hasattr(pp, 'make_rotation'), reason='PyPulseq version does not provide make_rotation (rotation extension)'
)


def test_default_seq_duration(system_defaults):
    """Test if default values result in expected sequence duration."""
    seq, _ = create_seq(system=system_defaults, **{**DEFAULT_KWARGS, 'n_spokes': 200, 'n_dummy_excitations': 5})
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
@pytest.mark.parametrize('spoke_type', ['full', 'half'])
def test_seq_variants(system_defaults, excitation, spoke_type):
    """Test that all excitation and spoke type combinations build and pass timing check."""
    seq, _ = create_seq(
        system=system_defaults,
        excitation=excitation,
        spoke_type=spoke_type,
        **DEFAULT_KWARGS,
    )
    assert seq.check_timing()[0]

    n_adc_blocks = sum(1 for i in range(1, len(seq.block_durations) + 1) if seq.get_block(i).adc is not None)
    assert n_adc_blocks == DEFAULT_KWARGS['n_spokes'] + 1  # spokes + noise scan


def test_seq_half_spoke_adc_samples(system_defaults):
    """Test that half spokes acquire at least half of the full spoke samples."""
    seq, _ = create_seq(system=system_defaults, spoke_type='half', **DEFAULT_KWARGS)
    expected_samples = int(np.ceil(DEFAULT_KWARGS['n_readout'] * 2 / 2))
    assert seq.get_block(2).adc.num_samples >= expected_samples


def test_seq_ramp_sampling_full_spokes_error(system_defaults):
    """Test that ramp sampling with full spokes raises an error."""
    with pytest.raises(ValueError):
        create_seq(system=system_defaults, spoke_type='full', ramp_sampling=True, **DEFAULT_KWARGS)


@pytest.mark.parametrize('excitation', ['block', 'slab'])
@pytest.mark.parametrize(('spoke_type', 'ramp_sampling'), [('full', False), ('half', False), ('half', True)])
@pytest.mark.parametrize(
    'use_rotation_extension',
    [False, pytest.param(True, marks=REQUIRES_MAKE_ROTATION)],
    ids=['rotate_3d', 'rotation_extension'],
)
def test_seq_trajectory_matches_kspace(system_defaults, excitation, spoke_type, ramp_sampling, use_rotation_extension):
    """Test that the trajectory written to the header matches the pypulseq k-space calculation."""
    fov = 128e-3
    readout_oversampling = 2
    delta_k = 1 / (fov * readout_oversampling)
    n_spokes = DEFAULT_KWARGS['n_spokes']

    seq, file_path = create_seq(
        system=system_defaults,
        excitation=excitation,
        spoke_type=spoke_type,
        ramp_sampling=ramp_sampling,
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
        prot.read_acquisition(spoke_ + 1).traj * delta_k for spoke_ in range(n_spokes)
    ]  # acquisition 0 is the noise scan; trajectory is stored in units of delta_k
    prot.close()

    max_deviation = 0.0
    for spoke_ in range(n_spokes):
        k_header = k_header_all[spoke_]
        k_pulseq = k_adc[:, (spoke_ + 1) * n_samples : (spoke_ + 2) * n_samples].T
        assert k_header.shape == k_pulseq.shape
        max_deviation = max(max_deviation, np.abs(k_header - k_pulseq).max())

    assert max_deviation < 0.05 * delta_k


@pytest.mark.parametrize('excitation', ['block', 'slab'])
def test_seq_ramp_sampling(system_defaults, excitation):
    """Test half spokes with ramp sampling: first sample at k-space center, shorter TE."""
    fov = 128e-3
    readout_oversampling = 2
    delta_k = 1 / (fov * readout_oversampling)
    n_half = int(np.ceil(DEFAULT_KWARGS['n_readout'] * readout_oversampling / 2))

    seq_ramp, _ = create_seq(
        system=system_defaults, excitation=excitation, spoke_type='half', ramp_sampling=True, fov=fov, **DEFAULT_KWARGS
    )
    seq_flat, _ = create_seq(
        system=system_defaults, excitation=excitation, spoke_type='half', ramp_sampling=False, fov=fov, **DEFAULT_KWARGS
    )

    n_samples = seq_ramp.get_block(2).adc.num_samples
    k_adc = seq_ramp.calculate_kspace()[0]
    k_first_spoke = np.linalg.norm(k_adc[:, n_samples : 2 * n_samples], axis=0)
    assert k_first_spoke[0] < 0.5 * delta_k
    assert k_first_spoke[-1] >= (n_half - 1) * delta_k

    assert seq_ramp.get_definition('TE') < seq_flat.get_definition('TE')


@pytest.mark.parametrize(('excitation', 'spoke_type'), [('block', 'full'), ('slab', 'half')])
@REQUIRES_MAKE_ROTATION
def test_seq_rotation_extension_equivalent(system_defaults, excitation, spoke_type):
    """Test that the rotation extension yields the same k-space and duration as explicit gradient rotation."""
    kwargs = {**DEFAULT_KWARGS, 'n_dummy_excitations': 5, 'v141_compatibility': False}
    seq_rot, _ = create_seq(system=system_defaults, excitation=excitation, spoke_type=spoke_type, **kwargs)
    seq_ext, _ = create_seq(
        system=system_defaults,
        excitation=excitation,
        spoke_type=spoke_type,
        use_rotation_extension=True,
        **kwargs,
    )

    np.testing.assert_allclose(seq_ext.calculate_kspace()[0], seq_rot.calculate_kspace()[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(seq_ext.duration()[0], seq_rot.duration()[0])
    assert seq_ext.check_timing()[0]
    # all dummy excitations reuse the direction of spoke 0
    assert len(seq_ext.rotation_library.data) == DEFAULT_KWARGS['n_spokes']
    assert len(seq_rot.rotation_library.data) == 0
    assert len(seq_ext.grad_library.data) < len(seq_rot.grad_library.data)


def test_seq_rotation_extension_v141_error(system_defaults):
    """Test that the rotation extension cannot be combined with Pulseq v1.4.1 compatibility."""
    with pytest.raises(ValueError):
        create_seq(system=system_defaults, use_rotation_extension=True, v141_compatibility=True, **DEFAULT_KWARGS)


@REQUIRES_MAKE_ROTATION
def test_seq_rotation_extension_seq_file(system_defaults, tmp_path, monkeypatch):
    """Test that the seq file declares the ROTATIONS extension and is smaller than the explicit version."""
    monkeypatch.chdir(tmp_path)
    _, file_rot = create_seq(system=system_defaults, v141_compatibility=False, **DEFAULT_KWARGS)
    _, file_ext = create_seq(
        system=system_defaults, use_rotation_extension=True, v141_compatibility=False, **DEFAULT_KWARGS
    )
    seq_rot_file = Path(str(file_rot) + '.seq')
    seq_ext_file = Path(str(file_ext) + '.seq')
    assert 'extension ROTATIONS' in seq_ext_file.read_text()
    assert seq_ext_file.stat().st_size < seq_rot_file.stat().st_size


def test_seq_encoding_train_balanced(system_defaults):
    """Test that the k-space center sample of each full spoke is at k = 0."""
    n_readout = DEFAULT_KWARGS['n_readout']
    readout_oversampling = 2
    fov = 128e-3
    seq, _ = create_seq(system=system_defaults, spoke_type='full', fov=fov, **DEFAULT_KWARGS)

    k_adc = seq.calculate_kspace()[0]  # shape (3, n_adc_samples)
    n_samples = n_readout * readout_oversampling
    k0_index = n_samples // 2
    delta_k = 1 / (fov * readout_oversampling)

    n_spokes = DEFAULT_KWARGS['n_spokes']
    k_spokes = k_adc[:, -n_spokes * n_samples :].reshape(3, n_spokes, n_samples).transpose(1, 2, 0)
    np.testing.assert_array_less(np.abs(k_spokes[:, k0_index, :]), 0.5 * delta_k)
    assert np.abs(np.abs(k_spokes).max() - n_samples / 2 * delta_k) < delta_k
