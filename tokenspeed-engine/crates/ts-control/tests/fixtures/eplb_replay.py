# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Recorded expert load through the live EPLB planners (``eplb.rs``'s ignored
``replays_a_recorded_load_through_the_live_planners``), on the CPU.

``input``: sum the ranks' ``*.expert-load.pt`` records (the EXPERT_LOAD
profile's, split by step kind: ``logical_count_by_step_kind``) and write the
test's input: the objectives ``[kinds][layers][logical]``, the seed placement
``[layers][slots]`` the live controller replans from (a pinned plan's
``physical_to_logical_map``, or main's trivial placement for
``--redundant R``: slot p holds expert p mod E) and the EP size.

``plans``: write each plan of the test's output as a pinnable plan,
``DIR/<planner>.pt`` with ``physical_to_logical_map``, for
``petit_layer.py --replica-balance`` or ``--init-expert-location``.

    python3 eplb_replay.py input --records R0.pt ... --seed trivial|PLAN.pt \\
        --redundant 32 --ep-size 8 --out replay-in.json
    TS_EPLB_REPLAY_IN=replay-in.json TS_EPLB_REPLAY_OUT=replay-out.json \\
        cargo test -p tokenspeed-control --test eplb -- --ignored replays
    python3 eplb_replay.py plans replay-out.json --out-dir plans/

Only torch: no TokenSpeed import, so no device.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _input(args: argparse.Namespace) -> None:
    objectives = None
    for path in args.records:
        record = torch.load(path, map_location="cpu", weights_only=True)
        if "logical_count_by_step_kind" not in record:
            raise SystemExit(f"{path} does not split its load by step kind")
        counts = record["logical_count_by_step_kind"].to(torch.int64)
        objectives = counts if objectives is None else objectives + counts
    layers, experts = objectives.shape[1:]
    if args.seed == "trivial":
        slots = experts + args.redundant
        seed = (torch.arange(slots) % experts).repeat(layers, 1)
    else:
        seed = torch.load(args.seed, map_location="cpu", weights_only=True)
        seed = seed["physical_to_logical_map"].to(torch.int64)
    if seed.shape[0] != layers or seed.shape[1] % args.ep_size:
        raise SystemExit(f"seed placement {tuple(seed.shape)} does not fit")
    Path(args.out).write_text(
        json.dumps(
            {
                "objectives": objectives.tolist(),
                "old_map": seed.tolist(),
                "ep_size": args.ep_size,
                "records": [Path(p).name for p in args.records],
                "seed": args.seed if args.seed == "trivial" else Path(args.seed).name,
            }
        )
        + "\n"
    )


def _plans(args: argparse.Namespace) -> None:
    out = json.loads(Path(args.replay_out).read_text())
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for name, rows in out["plans"].items():
        plan = {"physical_to_logical_map": torch.tensor(rows, dtype=torch.int64)}
        torch.save(plan, Path(args.out_dir) / f"{name}.pt")
        print(f"{name}: {out['moves'][name]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    put = sub.add_parser("input")
    put.add_argument("--records", nargs="+", required=True)
    put.add_argument("--seed", default="trivial")
    put.add_argument("--redundant", type=int, default=0)
    put.add_argument("--ep-size", type=int, required=True)
    put.add_argument("--out", required=True)
    plans = sub.add_parser("plans")
    plans.add_argument("replay_out")
    plans.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    (_input if args.mode == "input" else _plans)(args)


if __name__ == "__main__":
    main()
