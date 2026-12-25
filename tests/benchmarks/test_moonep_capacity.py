# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from io import StringIO

import pytest

from benchmarks.kernels.benchmark_moonep_capacity import (
    evaluate,
    pool_tiers,
    read_trace,
    tune,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPBufferPool,
)


def test_uneven_ranks_and_clipped_tier():
    tiers = pool_tiers(MoonEPBufferPool({}, max_tokens_per_rank=700))
    assert tiers == (128, 256, 512, 700)
    trace = read_trace(StringIO("37,129\n129,37\n700,700\n"), 700)
    result = evaluate(trace, tiers, topk=4)
    assert result.rank_padding == 2 * (129 - 37) * 4
    assert result.tier_padding == 2 * 2 * (256 - 129) * 4
    assert result.resident_tokens == 256 + 700
    assert result.buffers == 2


def test_smaller_tier_requires_room_for_spill():
    tiers = (128, 256, 512, 1024)
    trace = [(257,)] * 8 + [(385,)]
    # A 384 tier saves rows but would also open the unused 1024 buffer.
    assert tune(trace, tiers, topk=4).tiers == tiers

    trace.append((1024,))
    candidate = tune(trace, tiers, topk=4)
    assert candidate.tiers == (128, 256, 384, 1024)
    assert candidate.buffers == 2
    assert candidate.tier_padding == (8 * (384 - 257) + 1024 - 385) * 4
    # Replaying the chosen tiers on new traffic can expose a regression.
    assert evaluate([(512,)], candidate.tiers, topk=4).tier_padding == 512 * 4


@pytest.mark.parametrize("data", ["", "37,129\n37", "0,-1", "0,701"])
def test_invalid_trace(data):
    with pytest.raises(ValueError):
        read_trace(StringIO(data), 700)
