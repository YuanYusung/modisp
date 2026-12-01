"""CPU cost policy for eligible adaptive period grids."""
import numpy as np


def choose_cpu(*, batch_size, layers, periods, nmodes, wave, wet, group_velocity,
               anchor_stride):
    """Return whether to use anchors, and a reason for the public diagnostics.

    The caller has already checked eligibility and supplied sorted, unique
    periods. A homogeneous SH half-space has no guided mode to transport.
    """
    if wave == "love" and layers == 1:
        return False, "CPU independent search for a Love half-space with no guided modes"

    if wave == "love" and layers == 2 and nmodes == 1:
        return False, "CPU independent SH search for one requested mode in a two-layer model"

    # The native plan caps an anchor interval at 0.25 in log period. Broad
    # grids with frequent independent anchors rarely pay for their slopes.
    # In paired CPU runs, 50-layer Rayleigh models amortized slopes with
    # two potential targets per interval; shallow stacks generally needed
    # three. For a stride of two, shorter predictions stayed usable on some
    # coarser grids. Group output shares the phase-only decision so requesting
    # group velocities preserves the same phase roots.
    intervals = 4
    if anchor_stride == 2 or (wave == "rayleigh" and layers >= 32):
        intervals = 3
    log_periods = np.log(periods)
    spans = log_periods[intervals:] - log_periods[:-intervals]
    dense = 2 * np.count_nonzero(spans <= .25) >= spans.size
    if dense:
        return True, "CPU continuation amortizes anchor derivatives on closely spaced periods"
    return False, "CPU independent search avoids frequent anchor derivatives on widely spaced periods"
