"""Tests for GIRF Dyn triangle sequence."""

import pytest
from mrseq.sequences.girf_dyn_triangle import main as create_seq

EXPECTED_DUR = 385.1676  # defined 2026-12-21


def test_default_seq_duration(system_defaults):
    """Test if default values result in expected sequence duration."""
    seq, _ = create_seq(system=system_defaults, show_plots=False)
    duration = seq.duration()[0]
    assert duration == pytest.approx(EXPECTED_DUR)
