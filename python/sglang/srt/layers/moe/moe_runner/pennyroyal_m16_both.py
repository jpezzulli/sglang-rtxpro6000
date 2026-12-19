"""C1-C8 selector: verified fused M8 FC1 at the qualified W4 buckets, else M16 base."""

import logging

import torch

from . import penny_m8_fc1, penny_m16_base

_logger = logging.getLogger(__name__)
_logged = set()

# The physical launch buckets the M8 FC1 copy is qualified for, i.e. the buckets the
# served C1-C8 row counts (4, 8, 12, 16, 20, 24, 28, 32) round up to (4->4, 8->8,
# 12/16->16, 20/24/28/32->32); every other shape is the M16 base.
M8_BUCKETS = (4, 8, 16, 32)


def run_moe_w4a4(hidden_states, *args, **kwargs):
    csf, csfv = kwargs.get("csf"), kwargs.get("csf_verified")
    if hidden_states.shape[0] in M8_BUCKETS and csf == csfv == 28:
        fc1 = penny_m8_fc1
    else:
        fc1 = penny_m16_base
    result = fc1.run_moe_w4a4(hidden_states, *args, **kwargs)
    key = (
        hidden_states.shape[0],
        torch.cuda.is_current_stream_capturing(),
        fc1.__name__,
    )
    if key not in _logged:
        _logged.add(key)
        _logger.info(
            "PENNY_M8_FC1 rows=%d graph_capture=%s FC1=%s FC2=M16",
            key[0],
            key[1],
            "M8" if fc1 is penny_m8_fc1 else "M16",
        )
    return result
