"""Tests for the compatibility of all sequences with different system specifications."""

import importlib
import pkgutil
from copy import deepcopy

import mrseq.sequences
import pytest
from mrseq.utils.system_defaults import sys_a
from mrseq.utils.system_defaults import sys_b
from mrseq.utils.system_defaults import sys_c
from mrseq.utils.system_defaults import sys_defaults

SYSTEMS = {'sys_defaults': sys_defaults, 'sys_a': sys_a, 'sys_b': sys_b, 'sys_c': sys_c}

# all modules in mrseq.sequences are expected to provide a main() function creating the sequence
SEQUENCES = sorted(module.name for module in pkgutil.iter_modules(mrseq.sequences.__path__))


def _create_seq(sequence_name: str, system_name: str):
    """Create a sequence with default parameters for the given system."""
    sequence = importlib.import_module(f'mrseq.sequences.{sequence_name}')
    seq, _ = sequence.main(
        system=deepcopy(SYSTEMS[system_name]), show_plots=False, test_report=False, timing_check=False
    )
    return seq


def test_sequences_found():
    """Test that the automatic discovery of sequences works."""
    assert SEQUENCES


@pytest.mark.parametrize('system_name', SYSTEMS)
@pytest.mark.parametrize('sequence_name', SEQUENCES)
def test_seq_timing_on_system(sequence_name: str, system_name: str, tmp_path, monkeypatch):
    """Test that the sequence can be created without timing errors for different system specifications."""
    monkeypatch.chdir(tmp_path)
    seq = _create_seq(sequence_name, system_name)
    ok, error_report = seq.check_timing()
    assert ok, f'{len(error_report)} timing errors, e.g.: {error_report[:3]}'
