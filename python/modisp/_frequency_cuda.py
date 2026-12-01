"""Choose the frequency search for a single resident CUDA batch."""
import numpy as np


def choose_cuda(*, batch_size, layers, periods, nmodes, wave, wet, group_velocity,
                precision, sm_count, fp32_to_fp64, anchor_stride):
    """Return a search decision and a user-visible reason, without solving a trace."""
    if not sm_count or not fp32_to_fp64:
        return False, "CUDA independent search with unknown device throughput"
    if wave == "love":
        return False, "CUDA independent SH search avoids repeated Love window checks"
    if precision == "float32" and fp32_to_fp64 > 8:
        return False, "CUDA independent FP32 scan avoids FP64 anchor slopes on this device"

    # Independent search can fill the device with separate period jobs. The
    # measured crossover for dense solid Rayleigh is between 13 and 24 such
    # jobs per SM; wider grids need more work to recover the anchor overhead.
    traces_per_sm = batch_size * periods.size / sm_count
    steps = min(anchor_stride, 4, periods.size - 1)
    if steps < 1:
        return False, "CUDA independent search for a single period"
    log_periods = np.log(periods)
    spans = log_periods[steps:] - log_periods[:-steps]
    dense = 2 * np.count_nonzero(spans <= .04 * steps) >= spans.size
    required = 16 if dense else 192
    if wet:
        # Small fluid grids spend more time verifying windows or doing
        # independent reviews than a global scan.
        required = max(required, 64)
    # Anchor slopes scale with the requested prefix. Group calculations also
    # use the slopes, but did not switch the winner in the FP32/FP64 panels.
    required *= max(1., (nmodes + 2) / 7.) * max(1., 12 / layers)
    if traces_per_sm >= required:
        return True, "CUDA continuation amortizes anchor work across resident model-period traces"
    return False, "CUDA independent scan is cheaper for this grid and resident batch"
