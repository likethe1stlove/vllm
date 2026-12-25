# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Replay MoonEP buffer tiers on per-rank token counts without a GPU.

Each CSV row is one step, with one nonnegative count per EP rank, no header.
Use counts after sharding, before padding. Each trace starts with a cold pool.

    printf '37,129\n700,700\n700,640\n' > fit.csv
    printf '900,900\n' > holdout.csv
    python benchmarks/kernels/benchmark_moonep_capacity.py fit.csv \
        --holdout holdout.csv --max-tokens 2048 --topk 6

Rank padding brings each rank up to the step maximum. Tier padding rounds
that maximum up to the shared buffer capacity. Both count top-k assignments.
Resident tokens sum the capacities of distinct buffers used per rank. This
excludes segment alignment, allocator overhead, weight movement and timing.
"""

import argparse
import csv
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import TextIO

from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MOONEP_MIN_DISPATCH_TOKENS,
    MoonEPBufferPool,
)

Trace = list[tuple[int, ...]]


@dataclass(frozen=True)
class Replay:
    tiers: tuple[int, ...]
    rank_padding: int
    tier_padding: int
    resident_tokens: int
    buffers: int


def read_trace(stream: TextIO, limit: int) -> Trace:
    steps: Trace = []
    for line, row in enumerate(csv.reader(stream), 1):
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        sizes = tuple(map(int, row))
        if steps and len(sizes) != len(steps[0]):
            raise ValueError(f"Row {line} has a different EP size")
        if min(sizes) < 0 or max(sizes) > limit:
            raise ValueError(f"Row {line} has counts outside [0, {limit}]")
        steps.append(sizes)
    if not steps:
        raise ValueError("Empty token trace")
    return steps


def pool_tiers(pool: MoonEPBufferPool) -> tuple[int, ...]:
    tiers = [pool.capacity_for(0)]
    while tiers[-1] < pool.max_tokens_per_rank:
        tiers.append(pool.capacity_for(tiers[-1] + 1))
    return tuple(tiers)


def evaluate(steps: Trace, tiers: tuple[int, ...], topk: int) -> Replay:
    used = set()
    rank_padding = tier_padding = 0
    for sizes in steps:
        peak = max(sizes)
        capacity = tiers[bisect_left(tiers, peak)]
        used.add(capacity)
        rank_padding += (len(sizes) * peak - sum(sizes)) * topk
        tier_padding += len(sizes) * (capacity - peak) * topk
    return Replay(tiers, rank_padding, tier_padding, sum(used), len(used))


def tune(steps: Trace, tiers: tuple[int, ...], topk: int) -> Replay:
    """Lower one interior tier without opening another buffer on this trace."""
    peaks = sorted(max(sizes) for sizes in steps)
    best, best_saving = tiers, 0
    stride = MOONEP_MIN_DISPATCH_TOKENS
    for i in range(1, len(tiers) - 1):
        prev, cur, following = tiers[i - 1 : i + 2]
        start = bisect_right(peaks, prev)
        end = bisect_right(peaks, cur)
        if start == end:
            continue
        next_used = bisect_right(peaks, following) > end
        # For a given set of retained steps, only its smallest tier can win.
        choices = {((p + stride - 1) // stride) * stride for p in peaks[start:end]}
        for new in sorted(choices):
            if new >= cur:
                continue
            split = bisect_right(peaks, new, start, end)
            kept, spilled = split - start, end - split
            if spilled and not next_used:
                continue
            # Only steps previously using cur can change. EP and K are fixed.
            saving = kept * (cur - new) - spilled * (following - cur)
            if saving > best_saving:
                best = (*tiers[:i], new, *tiers[i + 1 :])
                best_saving = saving
    return evaluate(steps, best, topk)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("trace", help="CSV used to select a candidate")
    parser.add_argument("--holdout", help="Independent CSV for evaluation only")
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.topk < 1:
        parser.error("--max-tokens and --topk must be positive")

    traces = {}
    for name, path in (("fit", args.trace), ("holdout", args.holdout)):
        if path is None:
            continue
        try:
            with open(path, encoding="utf-8", newline="") as stream:
                traces[name] = read_trace(stream, args.max_tokens)
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if len(traces["fit"][0]) != len(traces[name][0]):
            parser.error("The fit and holdout EP sizes differ")

    tiers = pool_tiers(MoonEPBufferPool({}, max_tokens_per_rank=args.max_tokens))
    candidate = tune(traces["fit"], tiers, args.topk)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "trace",
            "policy",
            "steps",
            "ep",
            "topk",
            "tiers",
            "rank_padding",
            "tier_padding",
            "resident_tokens",
            "buffers",
        ]
    )
    for name, steps in traces.items():
        for policy, sizes in (("default", tiers), ("candidate", candidate.tiers)):
            result = evaluate(steps, sizes, args.topk)
            writer.writerow(
                [
                    name,
                    policy,
                    len(steps),
                    len(steps[0]),
                    args.topk,
                    ":".join(map(str, sizes)),
                    result.rank_padding,
                    result.tier_padding,
                    result.resident_tokens,
                    result.buffers,
                ]
            )


if __name__ == "__main__":
    main()
