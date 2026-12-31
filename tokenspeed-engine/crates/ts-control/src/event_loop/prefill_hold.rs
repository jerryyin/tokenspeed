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

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified from vllm/v1/core/sched/dp_prefill_hold.py at
// 124544149d2b97548cbac09ded95dbe51da9255f. See LICENSE-vllm.
// Rust port for TokenSpeed's post-plan gather and FIFO completions.

use std::time::Instant;

use ts_scheduler::PrefillOffer;

// The DEP8 C=1024 recipe. Elapsed periods and wait charges are in seconds,
// the fit is in milliseconds and thousands of prompt inputs.
const MAX_WAIT: f64 = 3.0;
const TTFT_WEIGHT: f64 = 0.16;
const STALL: f64 = 3.0;
const MAX_REJECTS: u8 = 5;

#[derive(Default)]
struct Cost {
    gram: [[f64; 3]; 3],
    rhs: [f64; 3],
    weight: f64,
    spread: f64,
    sigma: Option<f64>,
    coefficients: [f64; 3],
    fitted: bool,
}

impl Cost {
    fn predict(&self, peak: f64, total: f64) -> f64 {
        let [fixed, a, b] = self.coefficients;
        fixed + a * peak + b * total
    }

    fn diagonal(&self, i: usize) -> f64 {
        let d = self.gram[i][i];
        d + 1e-6 * d.max(1.0)
    }

    fn solve(&self) -> Option<[f64; 3]> {
        let mut rows = [[0.0; 4]; 3];
        for (i, row) in rows.iter_mut().enumerate() {
            row[..3].copy_from_slice(&self.gram[i]);
            row[i] = self.diagonal(i);
            row[3] = self.rhs[i];
        }
        for col in 0..3 {
            let norm = self
                .gram
                .iter()
                .map(|row| row[col].abs())
                .fold(0.0, f64::max);
            let mut best = col;
            for i in col + 1..3 {
                if rows[i][col].abs() > rows[best][col].abs() {
                    best = i;
                }
            }
            let pivot = rows[best][col];
            if norm < 1e-12 || pivot.abs() < 1e-4 * norm {
                return None;
            }
            rows.swap(best, col);
            for v in &mut rows[col][col..] {
                *v /= pivot;
            }
            let normalized = rows[col];
            for (i, row) in rows.iter_mut().enumerate() {
                let factor = row[col];
                if i != col && factor != 0.0 {
                    for j in col..4 {
                        row[j] -= factor * normalized[j];
                    }
                }
            }
        }
        Some(rows.map(|row| row[3]))
    }

    // A negative unconstrained optimum puts the constrained one on a
    // boundary. Try all three axes and all three coordinate planes.
    fn nonnegative(&self, mean: f64) -> [f64; 3] {
        let mut best = [mean.max(0.0), 0.0, 0.0];
        let mut loss = f64::INFINITY;
        for (i, j) in [(0, 0), (1, 1), (0, 1), (2, 2), (0, 2), (1, 2)] {
            let mut x = [0.0; 3];
            let d = self.diagonal(i);
            if i == j {
                x[i] = self.rhs[i] / d;
            } else {
                let e = self.diagonal(j);
                let cross = self.gram[i][j];
                let det = d * e - cross * cross;
                if det.abs() < 1e-8 * d * e {
                    continue;
                }
                x[i] = (self.rhs[i] * e - self.rhs[j] * cross) / det;
                x[j] = (d * self.rhs[j] - cross * self.rhs[i]) / det;
            }
            if x.iter().any(|&v| v < 0.0) {
                continue;
            }
            let objective = (0..3)
                .map(|k| {
                    x[k] * ((0..3).map(|l| self.gram[k][l] * x[l]).sum::<f64>() - 2.0 * self.rhs[k])
                })
                .sum::<f64>();
            if objective < loss {
                best = x;
                loss = objective;
            }
        }
        best
    }

    fn observe(&mut self, peak: f64, total: f64, extra_ms: f64) {
        let y = extra_ms.max(0.0);
        let err = (y - self.predict(peak, total)).abs();
        let wt = match self.sigma {
            Some(s) if err > 3.0 * s => 3.0 * s / err,
            _ => 1.0,
        };
        self.sigma = Some(self.sigma.map_or(err, |s| 0.95 * s + 0.05 * err));
        let keep = 1.0 - 1.0 / 200.0;
        self.weight = keep * self.weight + wt;
        self.spread = keep * self.spread + wt * (total - peak).powi(2);
        let phi = [1.0, peak, total];
        for i in 0..3 {
            self.rhs[i] = keep * self.rhs[i] + wt * phi[i] * y;
            for j in 0..3 {
                self.gram[i][j] = keep * self.gram[i][j] + wt * phi[i] * phi[j];
            }
        }
        let w = self.weight;
        let mean = self.rhs[0] / w;
        if w >= 4.0 && self.spread / w > 1e-3 {
            if let Some(solution) = self.solve() {
                self.coefficients = if solution.iter().any(|&v| v < 0.0) {
                    self.nonnegative(mean)
                } else {
                    solution
                };
                self.fitted = true;
                return;
            }
        }
        let m = self.gram[0][1] / w;
        if self.fitted {
            let estimate = self.predict(m, self.gram[0][2] / w);
            if estimate > 1e-6 && mean > 0.0 {
                for v in &mut self.coefficients {
                    *v *= mean / estimate;
                }
            }
            return;
        }
        let variance = self.gram[1][1] / w - m * m;
        if w < 2.0 || variance <= 1e-4 {
            self.coefficients = [mean.max(0.0), 0.0, 0.0];
        } else {
            let a = ((self.rhs[1] / w - m * mean) / variance).max(0.0);
            self.coefficients = if mean < a * m {
                [
                    0.0,
                    (self.rhs[1] / self.gram[1][1].max(1e-12)).max(0.0),
                    0.0,
                ]
            } else {
                [mean - a * m, a, 0.0]
            };
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Decision {
    Invalid,
    NoDecode,
    Cold,
    NoLocalDecode,
    Blocked,
    Idle,
    Nothing,
    Deadline,
    Wait,
    Cost,
}

impl Decision {
    pub(super) fn holds(self) -> bool {
        matches!(self, Self::Wait | Self::Idle)
    }
}

// The first nine columns belong to dp_round. Only the experiment appends
// these fields. A negative completion is a dummy or no completion, zero
// is a completed decode. Publish intervals, never absolute rank clocks.
const BASE: usize = 9;
pub(super) const WIDTH: usize = BASE + 8;
struct Row<'a>(&'a [i64]);

impl Row<'_> {
    fn done(&self) -> i64 {
        self.0[BASE]
    }
    fn period(&self) -> f64 {
        self.0[BASE + 1] as f64 / 1e9
    }
    fn work(&self) -> bool {
        self.0[BASE + 2] != 0
    }
    fn offer(&self) -> i64 {
        self.0[BASE + 3]
    }
    fn decodes(&self) -> i64 {
        self.0[BASE + 4]
    }
    fn queued(&self) -> i64 {
        self.0[BASE + 5]
    }
    fn budget(&self) -> i64 {
        self.0[BASE + 6]
    }
    fn active(&self) -> bool {
        self.0[BASE + 7] != 0
    }
}

#[derive(Default)]
struct History {
    cost: Cost,
    decode: Option<f64>,
    initial: Vec<f64>,
    decode_at: f64,
    decode_rejects: u8,
    mix_rejects: u8,
}

impl History {
    fn learn(&mut self, clock: f64, period: f64, peak: i64, total: i64) {
        if period <= 0.0 || peak < 0 {
            return;
        }
        if peak > 0 {
            let Some(decode) = self.decode else { return };
            let (m, s) = (peak as f64 / 1e3, total as f64 / 1e3);
            if self.cost.weight >= 1.0 && period >= STALL * (decode + self.cost.predict(m, s) / 1e3)
            {
                self.mix_rejects += 1;
                if self.mix_rejects < MAX_REJECTS {
                    return;
                }
            }
            self.mix_rejects = 0;
            self.cost.observe(m, s, (period - decode) * 1e3);
            return;
        }
        if self.initial.len() < 3 {
            self.initial.push(period);
            self.initial.sort_by(f64::total_cmp);
            self.decode = Some(self.initial[(self.initial.len() - 1) / 2]);
        } else if let Some(old) = self.decode {
            if period < STALL * old {
                let w = (-(clock - self.decode_at) / 10.0).exp();
                self.decode = Some(w * old + (1.0 - w) * period);
            } else {
                self.decode_rejects += 1;
                if self.decode_rejects < MAX_REJECTS {
                    return;
                }
                self.decode = Some(period);
            }
            self.decode_rejects = 0;
        }
        self.decode_at = clock;
    }
}

#[derive(Default)]
pub(super) struct Policy {
    last_sync: Option<Instant>,
    completed: Option<i64>,
    ranks: usize,
    history: History,
    clock: f64,
    sampled: bool,
    held: Option<f64>,
    rent: f64,
    previous_queue: f64,
    hold: bool,
}

impl Policy {
    pub(super) fn finish(&mut self, tokens: i64) {
        self.completed = Some(tokens);
    }

    pub(super) fn publish(
        &mut self,
        now: Instant,
        offer: PrefillOffer,
        active: bool,
        row: &mut [i64; WIDTH],
    ) {
        let elapsed = self
            .last_sync
            .replace(now)
            .map_or(0, |prev| now.duration_since(prev).as_nanos());
        row[BASE..].copy_from_slice(&[
            self.completed.take().unwrap_or(-1),
            i64::try_from(elapsed).unwrap_or(i64::MAX),
            i64::from(offer.work),
            i64::from(offer.tokens),
            i64::from(offer.decodes),
            i64::from(offer.queued),
            i64::from(offer.budget),
            i64::from(active || offer.active),
        ]);
    }

    pub(super) fn allows(&self, local_decode: bool) -> bool {
        !self.hold || !local_decode
    }

    fn clear(&mut self) {
        self.held = None;
        self.rent = 0.0;
        self.previous_queue = 0.0;
        self.hold = false;
    }

    pub(super) fn update(&mut self, gathered: &[Vec<i64>]) -> Decision {
        if gathered.is_empty()
            || gathered
                .iter()
                .any(|r| r.len() != WIDTH || r[BASE] < -1 || r[BASE + 1..].iter().any(|&x| x < 0))
        {
            self.clear();
            return Decision::Invalid;
        }
        let rows = || gathered.iter().map(|r| Row(r));
        if self.ranks != gathered.len() {
            self.history = History::default();
            self.ranks = gathered.len();
        }
        let period = rows().map(|r| r.period()).sum::<f64>() / self.ranks as f64;
        self.clock += period;
        let peak = rows().map(|r| r.done()).max().unwrap();
        if self.sampled {
            self.history.learn(
                self.clock,
                period,
                peak,
                rows().map(|r| r.done().max(0)).sum(),
            );
        }
        self.sampled = true;
        if let Some(held) = &mut self.held {
            if peak <= 0 {
                *held += period;
                self.rent += TTFT_WEIGHT * self.previous_queue * period;
            }
        }
        let queued = rows().map(|r| r.queued() as f64).sum::<f64>();
        let reason = self.decide(gathered, queued);
        if reason == Decision::Wait {
            self.held.get_or_insert(0.0);
            self.previous_queue = queued;
        } else {
            self.clear();
        }
        self.hold = reason.holds();
        // Consensus idle is different from a speculative Idle hold. An
        // empty plan with pending requests or an outstanding result is live.
        if !rows().any(|r| r.active()) {
            self.clear();
            self.sampled = false;
            self.completed = None;
        }
        reason
    }

    fn decide(&self, gathered: &[Vec<i64>], queued: f64) -> Decision {
        let rows = || gathered.iter().map(|r| Row(r));
        let decodes = rows().map(|r| r.decodes() as f64).sum::<f64>();
        if decodes == 0.0 {
            return Decision::NoDecode;
        }
        let c = &self.history.cost;
        let Some(decode) = self.history.decode.filter(|_| c.weight >= 1.0) else {
            return Decision::Cold;
        };
        if rows().any(|r| r.decodes() == 0 && r.offer() > 0) {
            return Decision::NoLocalDecode;
        }
        let available = || rows().filter(|r| !r.work() || r.offer() > 0);
        let n = available().count() as f64;
        if n == 0.0 {
            return Decision::Blocked;
        }
        let [fixed, a, _] = c.coefficients;
        if !rows().any(|r| r.work()) {
            let amort = if n > 1.0 {
                (fixed + a * (c.gram[0][1] / c.weight)) * (1.0 - 1.0 / n)
            } else {
                fixed
            };
            return if 0.5 * decodes * (amort / 1e3) > TTFT_WEIGHT * decode {
                Decision::Idle
            } else {
                Decision::Nothing
            };
        }
        let s = rows().map(|r| r.offer() as f64).sum::<f64>() / 1e3;
        if s == 0.0 {
            return Decision::Blocked;
        }
        let m = rows().map(|r| r.offer()).max().unwrap() as f64 / 1e3;
        let remaining = MAX_WAIT - self.held.unwrap_or(0.0);
        if remaining <= 0.0 {
            return Decision::Deadline;
        }
        let capacity = available().map(|r| r.budget() as f64).sum::<f64>() / 1e3;
        let fixed_waste = if capacity > 0.0 {
            fixed * (1.0 - s / capacity).max(0.0)
        } else {
            0.0
        };
        let peak_waste = a * (m - s / n).max(0.0);
        let buy = 0.5 * decodes * (fixed_waste + peak_waste) / 1e3;
        if self.rent + TTFT_WEIGHT * queued * decode.min(remaining) < buy {
            Decision::Wait
        } else {
            Decision::Cost
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathered_periods_peaks_and_totals_match_the_reference() {
        use Decision::*;
        let mut policy = Policy::default();
        // Two rank clocks straddle the period supplied to the reference.
        // -1 is a dummy, including when only its peer finished.
        let rows = |ms: i64, left: i64, right: i64, queue: i64| {
            [left, right]
                .into_iter()
                .enumerate()
                .map(|(rank, done)| {
                    let mut row = vec![0; WIDTH];
                    let nanos = ms * if rank == 0 { 500_000 } else { 1_500_000 };
                    row[BASE..].copy_from_slice(&[done, nanos, 1, 500, 10, queue, 32708, 1]);
                    row
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(policy.update(&rows(0, -1, -1, 1)), Cold);
        assert_eq!(policy.update(&rows(10, 0, -1, 1)), Cold);
        for (ms, left, right) in [
            (200, 3000, 3000),
            (100, 1000, -1),
            (155, 3000, 2000),
            (170, 4000, -1),
            (230, 4000, 4000),
            (166, 2000, 2000),
        ] {
            assert_eq!(policy.update(&rows(ms, left, right, 1)), Wait);
            assert_eq!(policy.rent, 0.0);
        }
        let [f, a, b] = policy.history.cost.coefficients;
        assert!((f - 71.57644745789773).abs() < 1e-8);
        assert!((a - 4.205179659015222).abs() < 1e-8);
        assert!((b - 16.43494534377645).abs() < 1e-8);
        for (queue, rent) in [(1, 0.0032), (159, 0.0064)] {
            assert_eq!(policy.update(&rows(10, -1, -1, queue)), Wait);
            assert!((policy.rent - rent).abs() < 1e-12);
        }
        assert_eq!(policy.update(&rows(3000, -1, -1, 1)), Deadline);
    }

    #[test]
    fn fit_matches_the_reference_on_the_boundary_and_without_spread() {
        let close = |actual: [f64; 3], expected: [f64; 3]| {
            for (x, y) in actual.into_iter().zip(expected) {
                assert!((x - y).abs() < 1e-8, "{x} != {y}");
            }
        };
        let mut boundary = Cost::default();
        for (m, s, y) in [
            (1., 1., 70.),
            (3., 6., 90.),
            (2., 4., 60.),
            (5., 6., 80.),
            (4., 4., 60.),
        ] {
            boundary.observe(m, s, y);
        }
        close(
            boundary.coefficients,
            [57.392682201547316, 0., 3.465797729283261],
        );
        let mut single = Cost::default();
        for (m, y) in [(1., 15.), (2., 35.), (3., 55.)] {
            single.observe(m, m, y);
        }
        close(single.coefficients, [0., 17.85969423819929, 0.]);
    }

    #[test]
    fn decode_warmup_and_repeated_stalls_follow_the_reference() {
        let mut h = History::default();
        for (i, x) in [1.0, 0.01, 0.02].into_iter().enumerate() {
            h.learn(i as f64, x, 0, 0);
        }
        assert_eq!(h.decode, Some(0.02));
        for i in 1..=4 {
            h.learn(2.0 + i as f64, 1.0, 0, 0);
            assert_eq!(h.decode, Some(0.02));
        }
        h.learn(7., 1., 0, 0);
        assert_eq!(h.decode, Some(1.0));
        h.learn(17., 0.5, 0, 0);
        assert!((h.decode.unwrap() - (0.5 + 0.5 / std::f64::consts::E)).abs() < 1e-12);
        h.learn(18., 1., 100, 100);
        for i in 1..=4 {
            h.learn(18. + 4. * i as f64, 4., 100, 100);
            assert_eq!(h.cost.weight, 1.);
        }
        h.learn(38., 4., 100, 100);
        assert!(h.cost.weight > 1.);
    }
}
