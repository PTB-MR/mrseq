"""3D Seiffert spiral FLASH sequence."""

from pathlib import Path
from typing import Literal

import ismrmrd
import numpy as np
import pypulseq as pp
from raw2ismrmrd.utils import Fov
from raw2ismrmrd.utils import Limits
from raw2ismrmrd.utils import MatrixSize
from raw2ismrmrd.utils import create_header

from mrseq.utils import piecewise_linear_gradient_moment
from mrseq.utils import round_to_raster
from mrseq.utils import seiffert_rotation_matrices
from mrseq.utils import seiffert_spiral_interleaf
from mrseq.utils import sys_defaults
from mrseq.utils import write_sequence


def estimate_n_interleaves(fov: float, n_readout: int, grad_readout: np.ndarray, raster_time: float) -> int:
    """Estimate the number of interleaves to fulfill the Nyquist criterion for a spherical k-space.

    Parameters
    ----------
    fov
        Isotropic field of view (in meters).
    n_readout
        Number of frequency encoding steps.
    grad_readout
        Readout gradient waveform of a single interleaf, shape (n, 3) in Hz/m.
    raster_time
        Gradient raster time (in seconds).

    Returns
    -------
    n_interleaves
        Estimated number of interleaves.
    """
    k_max = n_readout / (2 * fov)
    arc_length = float(np.linalg.norm(grad_readout, axis=1).sum() * raster_time)
    return int(np.ceil(4 * np.pi * k_max**3 / (3 * arc_length * (1 / fov) ** 2)))


def seiffert3d_flash_kernel(
    system: pp.Opts,
    te: float | None,
    tr: float | None,
    fov: float,
    n_readout: int,
    readout_duration: float,
    n_interleaves: int | None,
    modulus: float,
    radial_exponent: float,
    excitation: Literal['block', 'slab'],
    readout_oversampling: Literal[1, 2, 4],
    grad_scaling: float,
    slew_scaling: float,
    n_dummy_excitations: int,
    rf_duration: float,
    rf_flip_angle: float,
    rf_bwt: float,
    rf_apodization: float,
    rf_spoiling_phase_increment: float,
    gz_spoil_duration: float | None,
    gz_spoil_area: float,
    use_rotation_extension: bool,
    mrd_header_file: str | Path | None,
) -> tuple[pp.Sequence, float, float]:
    """Generate a 3D Seiffert spiral FLASH sequence.

    Each interleaf is a rotation of a single time-optimal Seiffert spiral readout starting at the k-space center.
    The k-space center is acquired at the start of the readout gradient.

    Parameters
    ----------
    system
        PyPulseq system limits object.
    te
        Desired echo time (TE) (in seconds). Minimum echo time is used if set to None.
    tr
        Desired repetition time (TR) (in seconds). Minimum repetition time is used if set to None.
    fov
        Isotropic field of view (in meters).
    n_readout
        Number of frequency encoding steps.
    readout_duration
        Maximum duration of the readout part of the Seiffert spiral waveform (in seconds).
    n_interleaves
        Number of interleaves. If None, the number of interleaves is estimated to fulfill the Nyquist criterion for
        a spherical k-space.
    modulus
        Modulus of the Jacobi elliptic functions of the Seiffert spiral, in the open interval (0, 1).
    radial_exponent
        Exponent of the radial density function of the Seiffert spiral, in (0, 1].
    excitation
        Excitation type: 'block' (non-selective block pulse) or 'slab' (slice selective sinc pulse covering the whole
        FOV in z direction).
    readout_oversampling
        Readout oversampling factor, commonly 2. This reduces aliasing artifacts.
    grad_scaling
        Scaling factor of the maximum gradient amplitude used for the waveform design.
    slew_scaling
        Scaling factor of the maximum slew rate used for the waveform design.
    n_dummy_excitations
        Number of dummy excitations before data acquisition to ensure steady state.
    rf_duration
        Duration of the rf excitation pulse (in seconds)
    rf_flip_angle
        Flip angle of rf excitation pulse (in degrees)
    rf_bwt
        Bandwidth-time product of rf excitation pulse (Hz * seconds). Only used for excitation = 'slab'.
    rf_apodization
        Apodization factor of rf excitation pulse. Only used for excitation = 'slab'.
    rf_spoiling_phase_increment
        RF spoiling phase increment (in degrees). Set to 0 for no RF spoiling.
    gz_spoil_duration
        Duration of spoiler gradient (in seconds). Set to None for minimum duration.
    gz_spoil_area
        Area of spoiler gradient (in 1/m). Set to 0 for no spoiler gradient.
    use_rotation_extension
        Rotate the interleaves on the scanner via the Pulseq rotation extension instead of rotating the gradient
        waveforms when creating the sequence. Results in much smaller seq files because the gradient waveform of the
        base interleaf is stored only once. Requires a PyPulseq version providing `make_rotation` and is not
        supported by the Pulseq v1.4.1 file format.
    mrd_header_file
        Filename of the ISMRMRD header file to be created. If None, no header file is created.

    Returns
    -------
    seq
        PyPulseq Sequence object
    min_te
        Shortest possible echo time.
    min_tr
        Shortest possible repetition time.

    """
    if readout_oversampling < 1:
        raise ValueError('Readout oversampling factor must be >= 1.')

    if n_dummy_excitations < 0:
        raise ValueError('Number of dummy excitations must be >= 0.')

    if use_rotation_extension and not hasattr(pp, 'make_rotation'):
        raise ValueError('The rotation extension requires a PyPulseq version providing `make_rotation`.')

    # create PyPulseq Sequence object and set system limits
    seq = pp.Sequence(system=system)

    # create excitation pulse and gradients
    gz = gzr = None
    if excitation == 'slab':
        rf, gz, gzr = pp.make_sinc_pulse(
            flip_angle=rf_flip_angle / 180 * np.pi,
            duration=rf_duration,
            slice_thickness=fov,
            apodization=rf_apodization,
            time_bw_product=rf_bwt,
            delay=system.rf_dead_time,
            system=system,
            return_gz=True,
            use='excitation',
        )
    elif excitation == 'block':
        rf = pp.make_block_pulse(
            flip_angle=rf_flip_angle / 180 * np.pi,
            duration=rf_duration,
            delay=system.rf_dead_time,
            system=system,
            use='excitation',
        )
    else:
        raise ValueError(f'Unknown excitation type {excitation}.')

    # design the Seiffert spiral interleaf waveform
    adc_dwell = system.grad_raster_time / readout_oversampling
    # the sample spacing along the readout never exceeds 1 / fov
    max_grad = min(system.max_grad * grad_scaling, 1 / (fov * adc_dwell))
    max_slew = system.max_slew * slew_scaling

    grad_readout, grad_rewinder, s_max = seiffert_spiral_interleaf(
        fov=fov,
        n_readout=n_readout,
        readout_duration=readout_duration,
        max_grad=max_grad,
        max_slew=max_slew,
        raster_time=system.grad_raster_time,
        modulus=modulus,
        radial_exponent=radial_exponent,
    )
    base_waveform = np.concatenate((grad_readout, grad_rewinder), axis=0)

    # create ADC; it covers exactly the readout part of the waveform
    n_adc = len(grad_readout) * readout_oversampling
    delay = round_to_raster(system.adc_dead_time, system.grad_raster_time, method='ceil')
    adc = pp.make_adc(num_samples=n_adc, dwell=adc_dwell, delay=delay, system=system)

    # estimate the number of interleaves to fulfill the Nyquist criterion for a spherical k-space
    if n_interleaves is None:
        n_interleaves = estimate_n_interleaves(fov, n_readout, grad_readout, system.grad_raster_time)
        print(f'\nEstimated number of interleaves = {n_interleaves}')

    # rotation matrices of the interleaves
    rotations = seiffert_rotation_matrices(n_interleaves)

    # base trajectory at the ADC sample times in 1/m
    adc_times = (np.arange(n_adc) + 0.5) * adc_dwell
    k_base = piecewise_linear_gradient_moment(base_waveform, system.grad_raster_time, adc_times)

    # create spoiler gradient
    gz_spoil = None
    if gz_spoil_area != 0:
        gz_spoil = pp.make_trapezoid(channel='z', system=system, area=gz_spoil_area, duration=gz_spoil_duration)

    # calculate minimum echo time; the k-space center is at the start of the readout gradient
    min_te = float(
        rf.shape_dur / 2  # time from center to end of RF pulse
        + max(rf.ringdown_time, gz.fall_time if gz is not None else 0)  # RF ringdown time or gradient fall time
        + (pp.calc_duration(gzr) if gzr is not None else 0)  # slab selection re-phasing gradient
        + delay  # delay of the readout gradient and ADC
    )

    # calculate echo time delay (te_delay)
    if te is None:
        te_delay = 0.0
    else:
        te_delay = round_to_raster(te - min_te, system.block_duration_raster)
        if te_delay < 0:
            raise ValueError(f'TE must be larger than {min_te * 1000:.3f} ms. Current value is {te * 1000:.3f} ms.')

    # duration of the rotated readout and rewinder waveform
    readout_duration_total = len(base_waveform) * system.grad_raster_time + delay

    # calculate minimum repetition time
    min_tr = (
        pp.calc_duration(*[event for event in (rf, gz) if event is not None])  # rf pulse
        + (pp.calc_duration(gzr) if gzr is not None else 0.0)  # slab selection re-phasing gradient
        + readout_duration_total  # readout and rewinder gradient
        + (pp.calc_duration(gz_spoil) if gz_spoil is not None else 0.0)  # gradient spoiler
    )

    # calculate repetition time delay (tr_delay)
    current_min_tr = min_tr + te_delay
    if tr is None:
        tr_delay = 0.0
    else:
        tr_delay = round_to_raster(tr - current_min_tr, system.block_duration_raster)
        if not tr_delay >= 0:
            raise ValueError(
                f'TR must be larger than {current_min_tr * 1000:.3f} ms. Current value is {tr * 1000:.3f} ms.'
            )

    print(f'\nCurrent echo time = {(min_te + te_delay) * 1000:.3f} ms')
    print(f'Current repetition time = {(current_min_tr + tr_delay) * 1000:.3f} ms')

    # with the rotation extension, the base waveform gradients are created only once
    if use_rotation_extension:
        base_waveform_gradients = [
            pp.make_arbitrary_grad(
                channel=channel,
                waveform=base_waveform[:, c],
                first=0,
                last=0,
                delay=delay,
                system=system,
            )
            for c, channel in enumerate(('x', 'y', 'z'))
        ]

    # choose initial rf phase offset
    rf_phase = 0.0
    rf_inc = 0.0

    # create header
    if mrd_header_file:
        hdr = create_header(
            traj_type='other',
            encoding_fov=Fov(x=fov, y=fov, z=fov),
            recon_fov=Fov(x=fov, y=fov, z=fov),
            encoding_matrix=MatrixSize(n_x=n_readout, n_y=n_readout, n_z=n_readout),
            recon_matrix=MatrixSize(n_x=n_readout, n_y=n_readout, n_z=n_readout),
            dwell_time=adc.dwell,
            slice_limits=Limits(min=0, max=0, center=0),
            k1_limits=Limits(min=0, max=n_interleaves, center=0),
        )

        # write header to file
        prot = ismrmrd.Dataset(mrd_header_file, 'w')
        prot.write_xml_header(hdr.toXML('utf-8'))

    # obtain noise samples
    seq.add_block(pp.make_label(label='LIN', type='SET', value=0), pp.make_label(label='SET', type='SET', value=0))
    seq.add_block(adc, pp.make_label(label='NOISE', type='SET', value=True))
    seq.add_block(pp.make_label(label='NOISE', type='SET', value=False))
    seq.add_block(pp.make_delay(system.rf_dead_time))

    if mrd_header_file:
        acq = ismrmrd.Acquisition()
        acq.resize(trajectory_dimensions=3, number_of_samples=adc.num_samples)
        prot.append_acquisition(acq)

    for interleaf_ in range(-n_dummy_excitations, n_interleaves):
        # calculate current phase_offset if rf_spoiling is activated
        if rf_spoiling_phase_increment > 0:
            rf.phase_offset = rf_phase / 180 * np.pi
            adc.phase_offset = rf_phase / 180 * np.pi

        # add excitation pulse
        if gz is not None:
            seq.add_block(rf, gz)
        else:
            seq.add_block(rf)

        # update rf phase offset for the next excitation pulse
        rf_inc = divmod(rf_inc + rf_spoiling_phase_increment, 360.0)[1]
        rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]

        # the slab refocus gradient is not rotated
        if gzr is not None:
            seq.add_block(gzr)

        if te_delay > 0:
            seq.add_block(pp.make_delay(te_delay))

        # rotate the waveform of the current interleaf in numpy, or attach the base waveform plus a rotation
        # extension event that is executed on the scanner
        rot = rotations[max(interleaf_, 0)]
        if use_rotation_extension:
            gradients = [*base_waveform_gradients, pp.make_rotation(rot_matrix=rot)]
        else:
            waveform = base_waveform @ rot.T
            gradients = [
                pp.make_arbitrary_grad(
                    channel=channel,
                    waveform=waveform[:, c],
                    first=0,
                    last=0,
                    delay=delay,
                    system=system,
                )
                for c, channel in enumerate(('x', 'y', 'z'))
            ]

        if interleaf_ >= 0:
            labels = [pp.make_label(label='LIN', type='SET', value=interleaf_)]
            seq.add_block(*gradients, adc, *labels)
        else:
            seq.add_block(*gradients)

        # the spoiler stays on the z-axis and is not rotated
        if gz_spoil is not None:
            seq.add_block(gz_spoil)

        # add delay in case TR > min_TR
        if tr_delay > 0:
            seq.add_block(pp.make_delay(tr_delay))

        if mrd_header_file and interleaf_ >= 0:
            # add acquisitions to metadata; the trajectory is stored in units of 1 / fov
            trajectory = (k_base @ rot.T * fov).astype(np.float32)

            acq = ismrmrd.Acquisition()
            acq.resize(trajectory_dimensions=3, number_of_samples=adc.num_samples)
            acq.traj[:] = trajectory
            prot.append_acquisition(acq)

    # close ISMRMRD file
    if mrd_header_file:
        prot.close()

    # write all required parameters in the seq-file header/definitions
    seq.set_definition('FOV', [fov, fov, fov])
    seq.set_definition('ReconMatrix', (n_readout, n_readout, n_readout))
    seq.set_definition('TE', te or min_te)
    seq.set_definition('TR', tr or min_tr)
    seq.set_definition('ReadoutOversamplingFactor', readout_oversampling)
    seq.set_definition('SeiffertModulus', modulus)
    seq.set_definition('SeiffertCurveLength', s_max)
    seq.set_definition('RadialExponent', radial_exponent)
    seq.set_definition('NInterleaves', n_interleaves)

    return seq, min_te, min_tr


def main(
    system: pp.Opts | None = None,
    te: float | None = None,
    tr: float | None = None,
    rf_flip_angle: float = 12,
    fov: float = 256e-3,
    n_readout: int = 96,
    readout_duration: float = 10e-3,
    n_interleaves: int | None = None,
    excitation: Literal['block', 'slab'] = 'block',
    n_dummy_excitations: int = 20,
    show_plots: bool = False,
    test_report: bool = True,
    timing_check: bool = True,
    use_rotation_extension: bool = True,
    v141_compatibility: bool = False,
) -> tuple[pp.Sequence, Path]:
    """Generate a 3D Seiffert spiral FLASH sequence.

    Parameters
    ----------
    system
        PyPulseq system limits object.
    te
        Desired echo time (TE) (in seconds). Minimum echo time is used if set to None.
    tr
        Desired repetition time (TR) (in seconds). Minimum repetition time is used if set to None.
    rf_flip_angle
        Flip angle of rf excitation pulse (in degrees)
    fov
        Isotropic field of view (in meters).
    n_readout
        Number of frequency encoding steps.
    readout_duration
        Maximum duration of the readout part of the Seiffert spiral waveform (in seconds).
    n_interleaves
        Number of interleaves. If None, the number of interleaves is estimated to fulfill the Nyquist criterion for
        a spherical k-space.
    excitation
        Excitation type: 'block' (non-selective) or 'slab' (slab selective covering the whole FOV in z direction).
    n_dummy_excitations
        Number of dummy excitations before data acquisition to ensure steady state.
    show_plots
        Toggles sequence plot.
    test_report
        Toggles advanced test report.
    timing_check
        Toggles timing check of the sequence.
    use_rotation_extension
        Rotate the interleaves on the scanner via the Pulseq rotation extension instead of rotating the gradient
        waveforms when creating the sequence. Results in much smaller seq files. Requires a PyPulseq version
        providing `make_rotation` and cannot be combined with `v141_compatibility`.
    v141_compatibility
        Save the sequence in pulseq v1.4.1 for backwards compatibility.

    Returns
    -------
    seq
        Sequence object of 3D Seiffert spiral FLASH sequence.
    file_path
        Path to the sequence file.
    """
    if system is None:
        system = sys_defaults

    if use_rotation_extension and v141_compatibility:
        raise ValueError(
            'The rotation extension is not supported in Pulseq v1.4.1. Set v141_compatibility=False to use it.'
        )

    # define settings of the Seiffert spiral readout
    modulus = 0.8  # modulus of the Jacobi elliptic functions of the Seiffert spiral
    radial_exponent = 1  # exponent of the radial density function
    readout_oversampling: Literal[1, 2, 4] = 2  # readout oversampling factor, commonly 2.
    grad_scaling = 0.9  # scaling factor of the maximum gradient amplitude
    slew_scaling = 0.9  # scaling factor of the maximum slew rate

    # define settings of rf excitation pulse
    rf_duration = 0.2e-3 if excitation == 'block' else 1.28e-3  # duration of the rf excitation pulse [s]
    rf_bwt = 4  # bandwidth-time product of rf excitation pulse [Hz*s]
    rf_apodization = 0.5  # apodization factor of rf excitation pulse

    # define spoiling
    gz_spoil_duration = None  # duration of spoiler gradient [s]
    gz_spoil_area = 4 * n_readout / fov  # area of spoiler gradient, 4 cycles per voxel
    rf_spoiling_phase_increment = 84  # RF spoiling phase increment [°]. Set to 0 for no RF spoiling.

    # resolve the number of interleaves before defining the filename; the design is cached in the kernel
    if n_interleaves is None:
        adc_dwell = system.grad_raster_time / readout_oversampling
        max_grad = min(system.max_grad * grad_scaling, 1 / (fov * adc_dwell))
        max_slew = system.max_slew * slew_scaling
        grad_readout, _, _ = seiffert_spiral_interleaf(
            fov=fov,
            n_readout=n_readout,
            readout_duration=readout_duration,
            max_grad=max_grad,
            max_slew=max_slew,
            raster_time=system.grad_raster_time,
            modulus=modulus,
            radial_exponent=radial_exponent,
        )
        n_interleaves = estimate_n_interleaves(fov, n_readout, grad_readout, system.grad_raster_time)
        print(f'\nEstimated number of interleaves = {n_interleaves}')

    # define sequence filename
    filename = (
        f'{Path(__file__).stem}_{int(fov * 1000)}fov_{n_readout}nx_{n_interleaves}ni_{round(readout_duration * 1e6)}us'
    )
    if use_rotation_extension:
        filename += '_rotext'

    output_path = Path.cwd() / 'output'
    output_path.mkdir(parents=True, exist_ok=True)

    # delete existing header file
    if (output_path / Path(filename + '_header.h5')).exists():
        (output_path / Path(filename + '_header.h5')).unlink()

    seq, _min_te, min_tr = seiffert3d_flash_kernel(
        system=system,
        te=te,
        tr=tr,
        fov=fov,
        n_readout=n_readout,
        readout_duration=readout_duration,
        n_interleaves=n_interleaves,
        modulus=modulus,
        radial_exponent=radial_exponent,
        excitation=excitation,
        readout_oversampling=readout_oversampling,
        grad_scaling=grad_scaling,
        slew_scaling=slew_scaling,
        n_dummy_excitations=n_dummy_excitations,
        rf_duration=rf_duration,
        rf_flip_angle=rf_flip_angle,
        rf_bwt=rf_bwt,
        rf_apodization=rf_apodization,
        rf_spoiling_phase_increment=rf_spoiling_phase_increment,
        gz_spoil_duration=gz_spoil_duration,
        gz_spoil_area=gz_spoil_area,
        use_rotation_extension=use_rotation_extension,
        mrd_header_file=output_path / Path(filename + '_header.h5'),
    )

    # check timing of the sequence
    if timing_check and not test_report:
        ok, error_report = seq.check_timing()
        if ok:
            print('\nTiming check passed successfully')
        else:
            print('\nTiming check failed! Error listing follows\n')
            print(error_report)

    # show advanced rest report
    if test_report:
        print('\nCreating advanced test report...')
        print(seq.test_report())

    # save seq-file to disk
    print(f"\nSaving sequence file '{filename}.seq' into folder '{output_path}'.")
    write_sequence(seq, str(output_path / filename), create_signature=True, v141_compatibility=v141_compatibility)

    if show_plots:
        seq.plot(time_range=(0, 10 * (tr or min_tr)))

    return seq, output_path / filename


if __name__ == '__main__':
    main()
