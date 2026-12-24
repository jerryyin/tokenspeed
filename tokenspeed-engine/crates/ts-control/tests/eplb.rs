// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! The EPLB solver and move planner against the Python ones
//! (`tests/fixtures/eplb.json`, from `compute_placement_maps` and
//! `plan_slot_moves`).

use serde_json::Value;
use ts_control::eplb::{plan_slot_moves, rebalance_experts, vector_lpt, Algorithm};

fn rows<T: TryFrom<i64>>(value: &Value) -> Vec<Vec<T>>
where
    T::Error: std::fmt::Debug,
{
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| T::try_from(v.as_i64().unwrap()).unwrap())
                .collect()
        })
        .collect()
}

fn pairs(value: &Value) -> Vec<(usize, usize)> {
    rows::<usize>(value)
        .into_iter()
        .map(|pair| (pair[0], pair[1]))
        .collect()
}

#[test]
fn placements_and_moves_match_the_python_eplb() {
    let path = format!("{}/tests/fixtures/eplb.json", env!("CARGO_MANIFEST_DIR"));
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let load: Vec<Vec<f64>> = rows::<i64>(&case["load"])
            .into_iter()
            .map(|row| row.into_iter().map(|c| c as f64).collect())
            .collect();
        let ep_size = case["ep_size"].as_u64().unwrap() as usize;
        let num_physical = case["num_physical"].as_u64().unwrap() as usize;
        let algorithm = Algorithm::resolve(case["algorithm"].as_str().unwrap(), None, 1).unwrap();
        let new_map = rebalance_experts(
            &load,
            num_physical,
            case["num_groups"].as_u64().map(|g| g as usize),
            case["num_nodes"].as_u64().unwrap() as usize,
            ep_size,
            algorithm,
        )
        .unwrap();
        let expected_map: Vec<Vec<usize>> = rows(&case["new_map"]);
        assert_eq!(new_map, expected_map, "{}", case["algorithm"]);

        let old_map: Vec<Vec<i32>> = rows(&case["old_map"]);
        let nodes: Vec<i64> = case["ep_rank_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_i64().unwrap())
            .collect();
        let new_map: Vec<Vec<i32>> = rows(&case["new_map"]);
        for (rank, layers) in case["moves"].as_array().unwrap().iter().enumerate() {
            for (layer, expected) in layers.as_array().unwrap().iter().enumerate() {
                let moves = plan_slot_moves(
                    &old_map[layer],
                    &new_map[layer],
                    rank,
                    &nodes,
                    num_physical / ep_size,
                )
                .unwrap();
                assert_eq!(
                    moves.recv,
                    pairs(&expected["recv"]),
                    "rank {rank} layer {layer}"
                );
                assert_eq!(
                    moves.send,
                    pairs(&expected["send"]),
                    "rank {rank} layer {layer}"
                );
                assert_eq!(moves.local_copy, pairs(&expected["local_copy"]));
                assert_eq!(moves.free_rider, pairs(&expected["free_rider"]));
            }
        }
    }
}

/// `vector_lpt` against the Python one (`tests/fixtures/eplb_vector_lpt.json`,
/// from `vector_lpt.rebalance_experts`): several loads of each layer balanced
/// as objectives, one of them empty in a case.
#[test]
fn vector_lpt_matches_the_python_planner() {
    let path = format!(
        "{}/tests/fixtures/eplb_vector_lpt.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let objectives: Vec<Vec<Vec<f64>>> = case["objectives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|kind| {
                rows::<i64>(kind)
                    .into_iter()
                    .map(|row| row.into_iter().map(|c| c as f64).collect())
                    .collect()
            })
            .collect();
        let new_map = vector_lpt(
            &objectives,
            case["num_physical"].as_u64().unwrap() as usize,
            case["ep_size"].as_u64().unwrap() as usize,
        )
        .unwrap();
        let expected: Vec<Vec<usize>> = rows(&case["new_map"]);
        assert_eq!(new_map, expected, "{} objectives", objectives.len());
    }
}

/// A recorded load through the live controller's planners, on the CPU
/// (`fixtures/eplb_replay.py` writes the input and turns the output into
/// pinnable plans). `TS_EPLB_REPLAY_IN`: `{"objectives": [kinds][layers]
/// [logical], "old_map": [layers][slots], "ep_size": n}`; `TS_EPLB_REPLAY_OUT`
/// gets the seed and every planner's placement (`deepseek`: main's, on the total;
/// `vector_lpt`: the step kinds as objectives; `vector_lpt_total`: their sum
/// as one) and its moves summed over the ranks and layers: slots received by
/// P2P, slots written (received, same-GPU and free-riders) and the most a
/// rank received.
#[test]
#[ignore = "a replay of a recorded load: set TS_EPLB_REPLAY_IN and TS_EPLB_REPLAY_OUT"]
fn replays_a_recorded_load_through_the_live_planners() {
    use ts_control::eplb::{Controller, EplbConfig, EplbSpecs};

    let input: Value = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("TS_EPLB_REPLAY_IN").unwrap()).unwrap(),
    )
    .unwrap();
    let objectives: Vec<Vec<Vec<i64>>> = input["objectives"]
        .as_array()
        .unwrap()
        .iter()
        .map(rows::<i64>)
        .collect();
    let old_map: Vec<Vec<i32>> = rows(&input["old_map"]);
    let ep_size = input["ep_size"].as_u64().unwrap() as usize;
    let (layers, logical, physical) = (old_map.len(), objectives[0][0].len(), old_map[0].len());
    let total: Vec<Vec<i64>> = (0..layers)
        .map(|l| {
            (0..logical)
                .map(|e| objectives.iter().map(|k| k[l][e]).sum())
                .collect()
        })
        .collect();
    // Per slot: each expert's load on its first replica (the sum check only).
    let counts: Vec<Vec<i64>> = (0..layers)
        .map(|l| {
            let mut seen = vec![false; logical];
            old_map[l]
                .iter()
                .map(|&e| {
                    let first = !std::mem::replace(&mut seen[e as usize], true);
                    if first {
                        total[l][e as usize]
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect();
    let nodes = vec![0i64; ep_size];
    let mut plans = serde_json::Map::new();
    let mut moves = serde_json::Map::new();
    // The seed itself, as a plan to weigh beside the others.
    plans.insert("seed".into(), serde_json::json!(old_map));
    moves.insert(
        "seed".into(),
        serde_json::json!({"received": 0, "written": 0}),
    );
    for (name, algorithm, split) in [
        ("deepseek", Algorithm::Deepseek, false),
        ("vector_lpt", Algorithm::VectorLpt, true),
        ("vector_lpt_total", Algorithm::VectorLpt, false),
    ] {
        let mut controller = Controller::new(EplbConfig {
            specs: EplbSpecs {
                num_layers: layers,
                num_logical_experts: logical,
                num_physical_experts: physical,
                ep_size,
                ep_rank: 0,
                ep_rank_nodes: nodes.clone(),
                all_to_all_ep: true,
                num_groups: None,
                num_nodes: 1,
            },
            draft_specs: None,
            rebalance_num_iterations: 1,
            window_size: 1,
            layers_per_chunk: layers,
            algorithm,
            commit_delay_forwards: 0,
        })
        .unwrap();
        controller.request_snapshot().unwrap();
        let start = std::time::Instant::now();
        controller
            .on_snapshot(
                counts.clone(),
                old_map.clone(),
                total.clone(),
                if split { objectives.clone() } else { vec![] },
            )
            .unwrap();
        let new_map = controller.placement_for_commit().unwrap().unwrap();
        let solve_ms = start.elapsed().as_secs_f64() * 1e3;
        controller.on_commit(new_map.clone()).unwrap();
        let (mut received, mut written, mut most) = (0usize, 0usize, 0usize);
        for rank in 0..ep_size {
            let mut rank_received = 0;
            for l in 0..layers {
                let m = plan_slot_moves(&old_map[l], &new_map[l], rank, &nodes, physical / ep_size)
                    .unwrap();
                rank_received += m.recv.len();
                written += m.recv.len() + m.local_copy.len() + m.free_rider.len();
            }
            received += rank_received;
            most = most.max(rank_received);
        }
        plans.insert(name.into(), serde_json::json!(new_map));
        moves.insert(
            name.into(),
            serde_json::json!({"received": received, "written": written,
                "most_received_by_a_rank": most, "solve_ms": solve_ms}),
        );
    }
    std::fs::write(
        std::env::var("TS_EPLB_REPLAY_OUT").unwrap(),
        serde_json::json!({"plans": plans, "moves": moves}).to_string(),
    )
    .unwrap();
}
