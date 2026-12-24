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

//! DeepSeek's expert-parallelism load balancer (`moe/eplb_algorithms/
//! deepseek.py`): replicate the loaded experts and pack the replicas onto
//! the GPUs, hierarchically over nodes when the expert groups divide them.
//! And vector LPT (`moe/eplb_algorithms/vector_lpt.py`): several loads of a
//! layer (the decode-only and the prefill-carrying steps') balanced as
//! separate objectives.
//!
//! The loads are integer route counts held as doubles, so every sum is
//! exact and the result matches the Python implementation's for equal
//! inputs: sorts are stable, ties go to the lowest index. Vector LPT's
//! shares are the same doubles computed in the same order as Python's.

/// The algorithm variant (`EplbAlgorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// Replicate and pack over all GPUs as one tier.
    Deepseek,
    /// Pack expert groups onto nodes first, then replicas onto each node's
    /// GPUs.
    DeepseekHierarchical,
    /// Longest processing time first over each layer's loads as separate
    /// objectives (`vector_lpt`): per GPU the larger of its normalised loads.
    VectorLpt,
}

impl Algorithm {
    /// `compute_algorithm`: `--eplb-algorithm`, with `auto` hierarchical
    /// when the model's expert groups divide over the nodes.
    pub fn resolve(raw: &str, num_groups: Option<i64>, num_nodes: i64) -> Result<Self, String> {
        match raw {
            "deepseek" => Ok(Self::Deepseek),
            "deepseek_hierarchical" => Ok(Self::DeepseekHierarchical),
            "vector_lpt" => Ok(Self::VectorLpt),
            "auto" => Ok(match num_groups {
                Some(groups) if groups % num_nodes == 0 => Self::DeepseekHierarchical,
                _ => Self::Deepseek,
            }),
            other => Err(format!("unknown EPLB algorithm {other:?}")),
        }
    }
}

/// Indices of `row` by descending value, ties in index order (a stable
/// descending sort).
fn sorted_descending(row: &[f64]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..row.len()).collect();
    indices.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    indices
}

/// Per row, an index for each item.
type Indices = Vec<Vec<usize>>;

/// `balanced_packing`: per row, put `n` weighted items into `num_packs`
/// packs of `n / num_packs` items, heaviest first into the lightest pack
/// with room. Returns each item's pack and its rank in the pack.
pub fn balanced_packing(
    weight: &[Vec<f64>],
    num_packs: usize,
) -> Result<(Indices, Indices), String> {
    let num_groups = weight.first().map_or(0, Vec::len);
    if num_packs == 0 || num_groups % num_packs != 0 {
        return Err(format!(
            "num_groups={num_groups} must be divisible by num_packs={num_packs}."
        ));
    }
    let per_pack = num_groups / num_packs;
    if per_pack == 1 {
        let identity: Vec<usize> = (0..num_groups).collect();
        return Ok((
            vec![identity; weight.len()],
            vec![vec![0; num_groups]; weight.len()],
        ));
    }
    let mut pack_index = vec![vec![0; num_groups]; weight.len()];
    let mut rank_in_pack = vec![vec![0; num_groups]; weight.len()];
    for (i, row) in weight.iter().enumerate() {
        let mut pack_weights = vec![0.0f64; num_packs];
        let mut pack_items = vec![0usize; num_packs];
        for group in sorted_descending(row) {
            // The first of the lightest packs with room.
            let mut best: Option<usize> = None;
            for pack in 0..num_packs {
                if pack_items[pack] < per_pack
                    && best.is_none_or(|b| pack_weights[pack] < pack_weights[b])
                {
                    best = Some(pack);
                }
            }
            let pack = best.ok_or("balanced_packing selected a full pack.")?;
            pack_index[i][group] = pack;
            rank_in_pack[i][group] = pack_items[pack];
            pack_weights[pack] += row[group];
            pack_items[pack] += 1;
        }
    }
    Ok((pack_index, rank_in_pack))
}

/// `replicate_experts`: per row, give the `num_phy - num_log` extra slots one
/// at a time to the expert with the highest load per replica. Returns each
/// physical slot's logical expert, its replica rank, and each expert's
/// replica count.
pub fn replicate_experts(
    weight: &[Vec<f64>],
    num_phy: usize,
) -> Result<(Indices, Indices, Indices), String> {
    let num_log = weight.first().map_or(0, Vec::len);
    if num_phy < num_log {
        return Err(format!(
            "num_phy={num_phy} must be greater than or equal to num_log={num_log}."
        ));
    }
    let mut phy2log = Vec::with_capacity(weight.len());
    let mut rank = Vec::with_capacity(weight.len());
    let mut logcnt = Vec::with_capacity(weight.len());
    for row in weight {
        let mut p2l: Vec<usize> = (0..num_phy).collect();
        let mut r = vec![0usize; num_phy];
        let mut count = vec![1usize; num_log];
        for slot in num_log..num_phy {
            let mut best = 0usize;
            let mut best_load = f64::NEG_INFINITY;
            for (expert, (&load, &replicas)) in row.iter().zip(&count).enumerate() {
                let per_replica = load / replicas as f64;
                if per_replica > best_load {
                    best_load = per_replica;
                    best = expert;
                }
            }
            p2l[slot] = best;
            r[slot] = count[best];
            count[best] += 1;
        }
        phy2log.push(p2l);
        rank.push(r);
        logcnt.push(count);
    }
    Ok((phy2log, rank, logcnt))
}

fn inverse(perm: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; perm.len()];
    for (index, &value) in perm.iter().enumerate() {
        inverse[value] = index;
    }
    inverse
}

/// `rebalance_experts_hierarchical`: the physical-to-logical map
/// `[layers, num_physical]` for `weight` `[layers, num_logical]`.
pub fn rebalance_experts_hierarchical(
    weight: &[Vec<f64>],
    num_physical: usize,
    num_groups: usize,
    num_nodes: usize,
    num_gpus: usize,
) -> Result<Vec<Vec<usize>>, String> {
    let num_layers = weight.len();
    let num_logical = weight.first().map_or(0, Vec::len);
    if num_groups == 0 || num_logical % num_groups != 0 {
        return Err(format!(
            "num_logical_experts={num_logical} must be divisible by num_groups={num_groups}."
        ));
    }
    let group_size = num_logical / num_groups;
    if num_nodes == 0 || num_groups % num_nodes != 0 {
        return Err(format!(
            "num_groups={num_groups} must be divisible by num_nodes={num_nodes}."
        ));
    }
    let groups_per_node = num_groups / num_nodes;
    if num_gpus == 0 || num_gpus % num_nodes != 0 {
        return Err(format!(
            "num_gpus={num_gpus} must be divisible by num_nodes={num_nodes}."
        ));
    }
    if num_physical % num_gpus != 0 {
        return Err(format!(
            "num_physical_experts={num_physical} must be divisible by num_gpus={num_gpus}."
        ));
    }
    let phy_per_gpu = num_physical / num_gpus;
    let log_per_node = num_logical / num_nodes;
    let phy_per_node = num_physical / num_nodes;

    // Step 1: expert groups onto nodes.
    let tokens_per_group: Vec<Vec<f64>> = weight
        .iter()
        .map(|row| {
            row.chunks(group_size)
                .map(|chunk| chunk.iter().sum())
                .collect()
        })
        .collect();
    let (group_pack, group_rank) = balanced_packing(&tokens_per_group, num_nodes)?;
    let log2mlog: Vec<Vec<usize>> = (0..num_layers)
        .map(|l| {
            (0..num_logical)
                .map(|e| {
                    let g = e / group_size;
                    (group_pack[l][g] * groups_per_node + group_rank[l][g]) * group_size
                        + e % group_size
                })
                .collect()
        })
        .collect();
    let mlog2log: Vec<Vec<usize>> = log2mlog.iter().map(|row| inverse(row)).collect();

    // Step 2: replicate within each node; rows are (layer, node).
    let tokens_per_mlog: Vec<Vec<f64>> = (0..num_layers)
        .flat_map(|l| {
            let weight = &weight[l];
            let mlog2log = &mlog2log[l];
            (0..num_nodes).map(move |n| {
                (0..log_per_node)
                    .map(|j| weight[mlog2log[n * log_per_node + j]])
                    .collect()
            })
        })
        .collect();
    let (phy2mlog, _, mlogcnt) = replicate_experts(&tokens_per_mlog, phy_per_node)?;

    // Step 3: replicas onto the node's GPUs.
    let tokens_per_phy: Vec<Vec<f64>> = tokens_per_mlog
        .iter()
        .zip(&phy2mlog)
        .zip(&mlogcnt)
        .map(|((tokens, p2m), counts)| p2m.iter().map(|&m| tokens[m] / counts[m] as f64).collect())
        .collect();
    let (pack, rank) = balanced_packing(&tokens_per_phy, num_gpus / num_nodes)?;
    let mut pphy2log = vec![vec![0usize; num_physical]; num_layers];
    for l in 0..num_layers {
        for n in 0..num_nodes {
            let row = l * num_nodes + n;
            let phy2pphy: Vec<usize> = pack[row]
                .iter()
                .zip(&rank[row])
                .map(|(&p, &r)| p * phy_per_gpu + r)
                .collect();
            let pphy2phy = inverse(&phy2pphy);
            for (pphy, &phy) in pphy2phy.iter().enumerate() {
                let mlog = phy2mlog[row][phy] + n * log_per_node;
                pphy2log[l][n * phy_per_node + pphy] = mlog2log[l][mlog];
            }
        }
    }
    Ok(pphy2log)
}

/// `rebalance_experts`: the placement for one load window,
/// `[layers, num_replicas]`.
pub fn rebalance_experts(
    weight: &[Vec<f64>],
    num_replicas: usize,
    num_groups: Option<usize>,
    num_nodes: usize,
    num_gpus: usize,
    algorithm: Algorithm,
) -> Result<Vec<Vec<usize>>, String> {
    match algorithm {
        Algorithm::DeepseekHierarchical => {
            let groups = num_groups.ok_or("the hierarchical EPLB algorithm needs expert groups")?;
            rebalance_experts_hierarchical(weight, num_replicas, groups, num_nodes, num_gpus)
        }
        Algorithm::Deepseek => rebalance_experts_hierarchical(weight, num_replicas, 1, 1, num_gpus),
        Algorithm::VectorLpt => vector_lpt(
            std::slice::from_ref(&weight.to_vec()),
            num_replicas,
            num_gpus,
        ),
    }
}

/// `vector_lpt.normalised_objectives`: one layer's `[K][E]` loads as
/// shares summing to 1, an empty one uniform.
fn normalised_objectives(loads: &[&[f64]]) -> Vec<Vec<f64>> {
    loads
        .iter()
        .map(|row| {
            let total: f64 = row.iter().sum();
            if total > 0.0 {
                row.iter().map(|v| v / total).collect()
            } else {
                vec![1.0 / row.len() as f64; row.len()]
            }
        })
        .collect()
}

/// `vector_lpt.replicate`: replicas per expert for `num_slots` slots, each
/// extra slot to the expert with the largest per-replica peak share, at most
/// one replica a rank (ties: lower expert id).
fn replicate_peaks(
    objectives: &[Vec<f64>],
    num_slots: usize,
    num_ranks: usize,
) -> Result<Vec<usize>, String> {
    let num_experts = objectives[0].len();
    if !(num_experts <= num_slots && num_slots <= num_ranks * num_experts) {
        return Err(format!(
            "{num_slots} slots cannot hold {num_experts} experts on {num_ranks} ranks"
        ));
    }
    let peak = peaks(objectives);
    let mut nrep = vec![1usize; num_experts];
    for _ in num_experts..num_slots {
        let (mut best, mut best_load) = (usize::MAX, -1.0f64);
        for expert in 0..num_experts {
            let per_replica = peak[expert] / nrep[expert] as f64;
            if nrep[expert] < num_ranks && per_replica > best_load {
                best = expert;
                best_load = per_replica;
            }
        }
        nrep[best] += 1;
    }
    Ok(nrep)
}

fn peaks(objectives: &[Vec<f64>]) -> Vec<f64> {
    (0..objectives[0].len())
        .map(|e| {
            objectives
                .iter()
                .map(|row| row[e])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect()
}

/// `vector_lpt.place`: replicas in descending per-replica peak share
/// (longest processing time first; ties: lower expert id), each to the rank
/// with a free slot and no replica of the expert that minimises the largest
/// of its loads after (ties: smaller sum, lower rank); a rank's slots hold
/// ascending logical ids.
fn place(objectives: &[Vec<f64>], nrep: &[usize], num_ranks: usize) -> Vec<usize> {
    let num_kinds = objectives.len();
    let slots_per_rank = nrep.iter().sum::<usize>() / num_ranks;
    let peak = peaks(objectives);
    let mut order: Vec<(f64, usize)> = nrep
        .iter()
        .enumerate()
        .flat_map(|(expert, &n)| std::iter::repeat_n((-peak[expert] / n as f64, expert), n))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut load = vec![vec![0.0f64; num_kinds]; num_ranks];
    let mut held: Vec<Vec<usize>> = vec![Vec::new(); num_ranks];
    for (_, expert) in order {
        let share: Vec<f64> = (0..num_kinds)
            .map(|k| objectives[k][expert] / nrep[expert] as f64)
            .collect();
        let mut best: Option<((f64, f64), usize)> = None;
        for rank in 0..num_ranks {
            if held[rank].len() >= slots_per_rank || held[rank].contains(&expert) {
                continue;
            }
            let after = (0..num_kinds).map(|k| load[rank][k] + share[k]);
            let max = after.clone().fold(f64::NEG_INFINITY, f64::max);
            let sum = after.fold(0.0f64, |acc, v| acc + v);
            let better = match best {
                None => true,
                Some(((best_max, best_sum), _)) => max
                    .total_cmp(&best_max)
                    .then(sum.total_cmp(&best_sum))
                    .is_lt(),
            };
            if better {
                best = Some(((max, sum), rank));
            }
        }
        let (_, rank) = best.expect("vector_lpt: every replica has a rank with room");
        held[rank].push(expert);
        for k in 0..num_kinds {
            load[rank][k] += share[k];
        }
    }
    held.into_iter()
        .flat_map(|mut experts| {
            experts.sort_unstable();
            experts
        })
        .collect()
}

/// `vector_lpt.rebalance_experts`: the placement `[layers, num_replicas]`
/// balancing every layer's `objectives[k][layer]` loads (`[K][layers]
/// [logical]`) as `K` objectives over `num_gpus` contiguous rank blocks.
/// With one objective it is plain LPT on that load.
pub fn vector_lpt(
    objectives: &[Vec<Vec<f64>>],
    num_replicas: usize,
    num_gpus: usize,
) -> Result<Vec<Vec<usize>>, String> {
    if objectives.is_empty() {
        return Err("vector_lpt needs at least one objective".to_owned());
    }
    if num_gpus == 0 || num_replicas % num_gpus != 0 {
        return Err(format!(
            "{num_replicas} slots do not divide over {num_gpus} ranks"
        ));
    }
    let num_layers = objectives[0].len();
    if objectives.iter().any(|kind| kind.len() != num_layers) {
        return Err("vector_lpt objectives differ in layer count".to_owned());
    }
    (0..num_layers)
        .map(|layer| {
            let loads: Vec<&[f64]> = objectives.iter().map(|k| k[layer].as_slice()).collect();
            if loads
                .iter()
                .any(|row| row.len() != loads[0].len() || row.is_empty())
            {
                return Err(format!(
                    "vector_lpt layer {layer}: objectives differ in experts"
                ));
            }
            let shares = normalised_objectives(&loads);
            let nrep = replicate_peaks(&shares, num_replicas, num_gpus)?;
            Ok(place(&shares, &nrep, num_gpus))
        })
        .collect()
}

/// Kuhn-Munkres: the assignment of rows to columns of a square `gain`
/// matrix with the largest total gain, as `assignment[row] = column`.
fn max_gain_assignment(gain: &[Vec<i64>]) -> Vec<usize> {
    let n = gain.len();
    let max = gain.iter().flatten().copied().max().unwrap_or(0);
    // Minimise max - gain; potentials over 1-based rows/columns, 0 a sentinel.
    let cost = |i: usize, j: usize| max - gain[i - 1][j - 1];
    let (mut u, mut v) = (vec![0i64; n + 1], vec![0i64; n + 1]);
    let (mut p, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (i64::MAX, 0usize);
            for j in 1..=n {
                if !used[j] {
                    let reduced = cost(i0, j) - u[i0] - v[j];
                    if reduced < minv[j] {
                        minv[j] = reduced;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut assignment = vec![0usize; n];
    for j in 1..=n {
        if p[j] != 0 {
            assignment[p[j] - 1] = j - 1;
        }
    }
    assignment
}

/// The same placement as `new`, with its rank blocks relabelled and each
/// block's experts reordered within it so that it keeps as many of `old`'s
/// slots as it can: every new block goes to the rank whose old block shares
/// the most of its experts (an assignment of largest total overlap), then
/// every expert the rank already holds keeps that slot. The rank loads are
/// a permutation of `new`'s, so the balance is the same; only the slots a
/// rebalance must receive shrink.
pub fn keep_old_slots(old: &[usize], new: &[usize], num_gpus: usize) -> Vec<usize> {
    let per_rank = new.len() / num_gpus;
    let blocks = |row: &[usize]| -> Vec<Vec<usize>> {
        row.chunks(per_rank).map(<[usize]>::to_vec).collect()
    };
    let (old_blocks, new_blocks) = (blocks(old), blocks(new));
    let overlap = |a: &[usize], b: &[usize]| -> i64 {
        let mut b = b.to_vec();
        a.iter()
            .filter(|e| match b.iter().position(|x| x == *e) {
                Some(i) => {
                    b.swap_remove(i);
                    true
                }
                None => false,
            })
            .count() as i64
    };
    let gain: Vec<Vec<i64>> = new_blocks
        .iter()
        .map(|block| old_blocks.iter().map(|held| overlap(block, held)).collect())
        .collect();
    let rank_of_block = max_gain_assignment(&gain);
    let mut out = vec![0usize; new.len()];
    for (block, &rank) in new_blocks.iter().zip(&rank_of_block) {
        let held = &old_blocks[rank];
        let mut rest = block.clone();
        let mut slots: Vec<Option<usize>> = held
            .iter()
            .map(|e| rest.iter().position(|x| x == e).map(|i| rest.remove(i)))
            .collect();
        let mut rest = rest.into_iter();
        for slot in slots.iter_mut().filter(|s| s.is_none()) {
            *slot = rest.next();
        }
        for (i, expert) in slots.into_iter().enumerate() {
            out[rank * per_rank + i] = expert.expect("a block fills its rank's slots");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every permutation of `0..n` (Heap's algorithm).
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn go(k: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if k <= 1 {
                out.push(a.clone());
                return;
            }
            for i in 0..k {
                go(k - 1, a, out);
                let j = if k % 2 == 0 { i } else { 0 };
                a.swap(j, k - 1);
            }
        }
        let mut out = Vec::new();
        go(n, &mut (0..n).collect(), &mut out);
        out
    }

    #[test]
    fn the_assignment_has_the_largest_total_gain() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as i64 % 9
        };
        for n in 1..=6 {
            for _ in 0..20 {
                let gain: Vec<Vec<i64>> =
                    (0..n).map(|_| (0..n).map(|_| next()).collect()).collect();
                let assignment = max_gain_assignment(&gain);
                let mut sorted = assignment.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "{gain:?}");
                let total = |a: &[usize]| (0..n).map(|i| gain[i][a[i]]).sum::<i64>();
                let best = permutations(n).iter().map(|p| total(p)).max().unwrap();
                assert_eq!(total(&assignment), best, "{gain:?}");
            }
        }
    }

    #[test]
    fn keeping_old_slots_relabels_blocks_and_keeps_each_kept_expert_in_place() {
        // Three ranks of three slots. The new plan holds the old blocks in
        // another rank order and another slot order: nothing needs to move.
        let old = [4, 0, 7, 1, 5, 2, 8, 3, 6];
        let new = [1, 2, 5, 3, 6, 8, 0, 4, 7];
        assert_eq!(keep_old_slots(&old, &new, 3), old);
        // One expert changes: it takes the freed slot; the rest stay.
        let new = [1, 2, 5, 3, 6, 8, 0, 4, 9];
        assert_eq!(keep_old_slots(&old, &new, 3), [4, 0, 9, 1, 5, 2, 8, 3, 6]);
        // Two replicas of expert 0 on one rank: one keeps its slot, the
        // other and the new expert fill the freed slots in plan order.
        let old = [0, 1, 2, 3, 4, 5];
        let new = [3, 1, 7, 6, 0, 0];
        assert_eq!(keep_old_slots(&old, &new, 2), [0, 6, 0, 3, 1, 7]);
    }

    #[test]
    fn vector_lpt_balances_each_objective_and_one_objective_is_lpt() {
        // Eight experts, two ranks of five slots: decode loads experts 0-1,
        // prefill experts 6-7; their sum is flat.
        let decode = vec![vec![40.0, 40.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0]];
        let prefill = vec![vec![0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 40.0, 40.0]];
        let map = vector_lpt(&[decode.clone(), prefill.clone()], 10, 2).unwrap();
        let rank_load = |row: &[usize], load: &[f64]| -> Vec<f64> {
            let mut replicas = vec![0usize; load.len()];
            row.iter().for_each(|&e| replicas[e] += 1);
            row.chunks(5)
                .map(|block| block.iter().map(|&e| load[e] / replicas[e] as f64).sum())
                .collect()
        };
        for load in [&decode[0], &prefill[0]] {
            let ranks = rank_load(&map[0], load);
            let mean = ranks.iter().sum::<f64>() / 2.0;
            assert!(ranks.iter().all(|&r| r <= 1.05 * mean), "{map:?} {ranks:?}");
        }
        // One objective: what `rebalance_experts` plans for vector_lpt.
        let one = vector_lpt(std::slice::from_ref(&decode), 10, 2).unwrap();
        let planned = rebalance_experts(&decode, 10, None, 1, 2, Algorithm::VectorLpt).unwrap();
        assert_eq!(one, planned);
        assert_eq!(
            Algorithm::resolve("vector_lpt", None, 1),
            Ok(Algorithm::VectorLpt)
        );
        assert!(vector_lpt(&[decode], 9, 2).is_err());
    }
}
