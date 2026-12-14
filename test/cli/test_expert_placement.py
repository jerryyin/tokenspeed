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

"""``ts expert-placement`` previews and pins the placement a recorded load gives."""

import json
import sys

import pytest
import torch

from tokenspeed.cli import expert_placement
from tokenspeed.runtime.moe.eplb_algorithms import EplbAlgorithm
from tokenspeed.runtime.moe.expert_location import (
    EXPERT_LOAD_RECORD_SUFFIX,
    ExpertLocationMetadata,
    compute_placement_maps,
)


def _run(capsys, *argv):
    with pytest.raises(SystemExit) as exit_info:
        expert_placement.main(list(argv))
    assert exit_info.value.code == 0
    return capsys.readouterr().out


def test_synthetic_load_reports_the_trivial_and_planned_balance(capsys):
    out = _run(
        capsys,
        "--synthetic-lognormal",
        "1.0",
        "--layers",
        "4",
        "--experts",
        "64",
        "--ep-size",
        "8",
        "--seed",
        "0",
        "--algorithm",
        "deepseek_refined",
        "--json",
    )
    report = json.loads(out)
    rows, summary = report["rows"], report["summary"]
    assert [row["layer"] for row in rows] == [0, 1, 2, 3]
    load = expert_placement.synthetic_load(1.0, 4, 64, 0)
    trivial = load.double().view(4, 8, 8).sum(-1)
    for row, loads in zip(rows, trivial):
        assert row["before"] == pytest.approx(float(loads.max() / loads.mean()))
        assert row["busiest_before"] == int(loads.argmax())
        assert row["bound"] - 1e-9 <= row["after"] <= row["before"]
    assert [row["routes"] for row in rows] == load.sum(-1).tolist()
    assert summary["routes_min"] == int(load.sum(-1).min())
    # 8 experts a rank leave little room; most of the excess still goes.
    assert summary["excess_removed"] > 0.75


def _write_records(directory, count_rows, ep_size):
    """One record per rank, as the EXPERT_LOAD profile writes them."""
    layers, experts = count_rows[0].shape
    for rank, physical in enumerate(count_rows):
        placement = ExpertLocationMetadata.from_physical_to_logical_map(
            torch.arange(experts).repeat(layers, 1),
            experts,
            ep_size=ep_size,
            ep_rank=rank,
            ep_rank_nodes=(0,) * ep_size,
        )
        torch.save(
            placement.load_record(physical),
            directory / f"run-DP{rank}{EXPERT_LOAD_RECORD_SUFFIX}",
        )


def test_records_are_merged_planned_and_pinned(tmp_path, capsys):
    torch.manual_seed(0)
    # Two ranks' counts of 2 layers x 8 experts, EP2; the hot experts sit on
    # rank 0 under the trivial placement.
    counts = [torch.randint(0, 50, (2, 8)) for _ in range(2)]
    counts[0][:, :2] += 400
    _write_records(tmp_path, counts, 2)
    plan = tmp_path / "plan.pt"
    out = _run(
        capsys,
        "--records",
        str(tmp_path),
        "--algorithm",
        "deepseek",
        "--out",
        str(plan),
    )
    merged = counts[0] + counts[1]
    expected, _ = compute_placement_maps(
        merged,
        num_physical_experts=8,
        ep_size=2,
        num_groups=None,
        num_nodes=1,
        algorithm=EplbAlgorithm.deepseek,
    )
    pinned = torch.load(plan, weights_only=True)["physical_to_logical_map"]
    assert torch.equal(pinned, expected.long())
    assert "wrote" in out and "excess removed" in out
    rows = expert_placement.balance(
        merged, torch.arange(8).repeat(2, 1), pinned, ep_size=2
    )
    assert all(row.after < row.before for row in rows)
    # the hot experts sit on rank 0 under the trivial placement
    assert [row.busiest_before for row in rows] == [0, 0]


def test_a_drafts_records_give_the_drafts_plan(tmp_path, capsys):
    """A DSpark draft's records (as files) plan the draft, pinned by
    --init-draft-expert-location; the target's by --init-expert-location."""
    torch.manual_seed(0)
    counts = [torch.randint(0, 50, (3, 8)) for _ in range(2)]
    counts[0][:, :2] += 400
    _write_records(tmp_path, counts, 2)
    for path in sorted(tmp_path.glob(f"*{EXPERT_LOAD_RECORD_SUFFIX}")):
        path.rename(
            path.with_name(path.name.replace(".expert-load", ".draft-expert-load"))
        )
    drafts = sorted(str(p) for p in tmp_path.glob("*.draft-expert-load.pt"))
    assert len(drafts) == 2
    plan = tmp_path / "draft-plan.pt"
    out = _run(
        capsys, "--records", *drafts, "--algorithm", "vector_lpt", "--out", str(plan)
    )
    assert f"wrote {plan}: pass it to --init-draft-expert-location" in out
    pinned = torch.load(plan, weights_only=True)["physical_to_logical_map"]
    assert pinned.shape == (3, 8)
    assert all(sorted(row.tolist()) == list(range(8)) for row in pinned)
    _write_records(tmp_path, counts, 2)
    out = _run(
        capsys,
        "--records",
        str(tmp_path),
        "--algorithm",
        "vector_lpt",
        "--out",
        str(plan),
    )
    assert f"wrote {plan}: pass it to --init-expert-location" in out


def test_a_synthetic_load_needs_its_shape(capsys):
    with pytest.raises(SystemExit, match="needs --ep-size"):
        expert_placement.main(["--synthetic-lognormal", "1", "--algorithm", "deepseek"])


def test_the_ts_entry_point_forwards_the_arguments(monkeypatch, capsys):
    from tokenspeed.cli import main

    argv = ["ts", "expert-placement", "--synthetic-lognormal", "0.5", "--layers"]
    argv += ["1", "--experts", "16", "--ep-size", "4", "--seed", "1"]
    argv += ["--algorithm", "deepseek_refined"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0
    assert "busiest/mean rank load" in capsys.readouterr().out


def test_a_given_plan_is_weighed_and_two_record_sets_compared(tmp_path, capsys):
    torch.manual_seed(0)
    counts = [torch.randint(0, 50, (2, 8)) for _ in range(2)]
    counts[0][:, :2] += 400
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_records(first, counts, 2)
    _write_records(second, [c.flip(-1) for c in counts], 2)
    plan = tmp_path / "plan.pt"
    derived = json.loads(
        _run(
            capsys,
            "--records",
            str(first),
            "--algorithm",
            "deepseek",
            "--out",
            str(plan),
            "--json",
        )
    )
    weighed = json.loads(
        _run(capsys, "--records", str(first), "--evaluate", str(plan), "--json")
    )
    # the plan weighed on its own load is the plan derived from it
    assert [r["after"] for r in weighed["rows"]] == [
        r["after"] for r in derived["rows"]
    ]
    same = json.loads(
        _run(
            capsys,
            "--records",
            str(first),
            "--evaluate",
            str(plan),
            "--compare-records",
            str(first),
            "--json",
        )
    )
    assert same["summary"]["same_busiest_layers"] == 2
    assert all(abs(r["correlation"] - 1) < 1e-9 for r in same["agreement"])
    # the flipped load puts its hot experts on rank 1 under the trivial placement
    other = json.loads(
        _run(
            capsys,
            "--records",
            str(first),
            "--evaluate",
            str(plan),
            "--compare-records",
            str(second),
            "--json",
        )
    )
    assert other["summary"]["same_busiest_layers"] == 0
    assert [r["busiest"] for r in other["agreement"]] == [[0, 1], [0, 1]]
    for argv in ([], ["--algorithm", "deepseek", "--evaluate", str(plan)]):
        with pytest.raises(SystemExit, match="--algorithm to derive"):
            expert_placement.main(["--records", str(first), *argv])


def _write_split_records(directory, decode, prefill):
    """Two ranks' records split by step kind (``[layers, experts]`` per kind)."""
    layers, experts = decode[0].shape
    for rank in range(2):
        placement = ExpertLocationMetadata.from_physical_to_logical_map(
            torch.arange(experts).repeat(layers, 1),
            experts,
            ep_size=2,
            ep_rank=rank,
            ep_rank_nodes=(0, 0),
        )
        placement.physical_load = torch.zeros(layers, experts, dtype=torch.int64)
        placement.load_by_step_kind = torch.stack([decode[rank], prefill[rank]])
        placement.forwards_by_step_kind = [3, 1]
        torch.save(
            placement.load_record(placement.physical_load),
            directory / f"run-DP{rank}{EXPERT_LOAD_RECORD_SUFFIX}",
        )


def test_two_objectives_balance_each_step_kind_and_are_previewed_per_kind(
    tmp_path, capsys
):
    # 1 layer, 4 experts over EP2. Decode steps load expert 0, prefill steps
    # experts 2 and 3; each rank recorded half of every count.
    decode = [torch.tensor([[3, 1, 1, 0]]), torch.tensor([[3, 1, 0, 1]])]
    prefill = [torch.tensor([[1, 0, 2, 2]]), torch.tensor([[0, 1, 2, 2]])]
    _write_split_records(tmp_path, decode, prefill)
    plan = tmp_path / "plan.pt"
    report = json.loads(
        _run(
            capsys,
            "--records",
            str(tmp_path),
            "--algorithm",
            "vector_lpt",
            "--objectives",
            "2d",
            "--out",
            str(plan),
            "--json",
        )
    )
    # vLLM's 2d objective (test_eplb_algorithm's hand-worked case): experts
    # 0 and 3 on rank 0, 1 and 2 on rank 1.
    pinned = torch.load(plan, weights_only=True)["physical_to_logical_map"]
    assert pinned.tolist() == [[0, 3, 1, 2]]
    kinds = report["step_kinds"]
    assert list(kinds) == ["decode", "prefill"]
    assert kinds["decode"]["forwards"] == 6 and kinds["prefill"]["forwards"] == 2
    # Trivial: decode ranks 8/2, prefill 2/8; planned: decode 7/3, prefill 5/5.
    (decode_row,) = kinds["decode"]["rows"]
    (prefill_row,) = kinds["prefill"]["rows"]
    assert decode_row["before"] == pytest.approx(1.6)
    assert decode_row["after"] == pytest.approx(1.4)
    assert prefill_row["before"] == pytest.approx(1.6)
    assert prefill_row["after"] == pytest.approx(1.0)
    assert decode_row["busiest_before"] == 0 and prefill_row["busiest_before"] == 1
    assert report["summary"]["objectives"] == "2d"
    # The same records planned on their sum balance the total, not the kinds.
    report = json.loads(
        _run(
            capsys,
            "--records",
            str(tmp_path),
            "--algorithm",
            "vector_lpt",
            "--json",
        )
    )
    (decode_row,) = report["step_kinds"]["decode"]["rows"]
    assert report["rows"][0]["after"] == pytest.approx(1.0)
    assert decode_row["after"] == pytest.approx(1.6)
    # The text preview names every kind's balance before and after.
    out = _run(
        capsys,
        "--records",
        str(tmp_path),
        "--algorithm",
        "vector_lpt",
        "--objectives",
        "2d",
    )
    assert "per step kind, busiest/mean rank load before -> after" in out
    assert "decode steps (6 forwards, 10 routes)" in out
    assert "prefill steps (2 forwards, 10 routes)" in out
    assert "1.6000 -> 1.4000  1.6000 -> 1.0000" in out


def test_two_objectives_need_records_split_by_step_kind(tmp_path, capsys):
    _write_records(tmp_path, [torch.ones(1, 4, dtype=torch.int64)] * 2, 2)
    for objectives in ("2d", "decode"):
        with pytest.raises(SystemExit, match="split by step kind"):
            expert_placement.main(
                [
                    "--records",
                    str(tmp_path),
                    "--algorithm",
                    "vector_lpt",
                    "--objectives",
                    objectives,
                ]
            )
    with pytest.raises(SystemExit, match="one objective"):
        expert_placement.main(
            [
                "--synthetic-lognormal",
                "1.0",
                "--layers",
                "1",
                "--experts",
                "8",
                "--ep-size",
                "2",
                "--seed",
                "0",
                "--algorithm",
                "vector_lpt",
                "--objectives",
                "2d",
            ]
        )
