//! Speculative decoding on the step-time model.
//!
//! A small draft model proposes `k` tokens for every sequence, one decode
//! step each; the target model then processes, in one step, the newest
//! confirmed token and the `k` proposals (`k + 1` tokens per sequence, with
//! logits at every one). Proposals are accepted in order until the first
//! rejection; the target's own token at that point (or after the last
//! proposal, if all were accepted) is emitted too. So a round emits between
//! 1 and `k + 1` tokens per sequence, and `k = 0` is ordinary decoding.
//!
//! Each proposal is accepted independently with probability α, drawn from
//! a seeded [`SplitMix64`]. With that model the expected number of tokens
//! per round is `(1 − α^(k+1)) ÷ (1 − α)`.
//!
//! Boundary: the acceptance rate is an input, not a measurement of any
//! pair of models; real acceptance is neither independent nor constant.
//! This is a decode loop on R2's step-time model, not a policy inside R2's
//! scheduler: there is no admission, preemption or memory pressure here,
//! and rejected proposals cost time but no cache management.

use super::{step, Step, Storage};
use crate::rng::SplitMix64;
use crate::serving::step_time::{SeqWork, StepModel};

/// Times a step of `work` with `sampled` logit positions, in nanoseconds.
pub trait Timer {
    fn target(&self, work: &[SeqWork], sampled: u64) -> f64;
    fn draft(&self, work: &[SeqWork], sampled: u64) -> f64;
}

/// The step-time model for a target and a draft model in one storage.
pub struct ModelTimer<'a> {
    pub target: &'a StepModel,
    pub draft: &'a StepModel,
    pub storage: Storage,
}

impl Timer for ModelTimer<'_> {
    fn target(&self, work: &[SeqWork], sampled: u64) -> f64 {
        step(self.target, self.storage, work, sampled).total_ns
    }

    fn draft(&self, work: &[SeqWork], sampled: u64) -> f64 {
        step(self.draft, self.storage, work, sampled).total_ns
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecConfig {
    pub batch: usize,
    /// Tokens in every sequence's cache at the start.
    pub context: u64,
    /// Tokens to emit per sequence.
    pub tokens: u64,
    /// Proposals per round (0: ordinary decoding).
    pub draft_len: u64,
    /// Acceptance probability in units of 1/1000.
    pub acceptance_per_mille: u32,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpecRun {
    pub total_ns: f64,
    pub target_ns: f64,
    pub draft_ns: f64,
    pub rounds: u64,
    /// Sequence-rounds (a round counts once per active sequence).
    pub sequence_rounds: u64,
    pub emitted: u64,
    pub proposed: u64,
    pub accepted: u64,
}

impl SpecRun {
    pub fn tokens_per_s(&self) -> f64 {
        self.emitted as f64 / self.total_ns * 1e9
    }

    pub fn tokens_per_sequence_round(&self) -> f64 {
        self.emitted as f64 / self.sequence_rounds as f64
    }
}

/// Options that the planted bug flips (`planted-bugs` builds only).
#[derive(Clone, Copy, Default)]
struct Options {
    /// The verification step is charged for `k` tokens instead of `k + 1`.
    verify_without_newest: bool,
}

fn simulate_with(c: &SpecConfig, timer: &dyn Timer, o: Options) -> SpecRun {
    assert!(c.batch > 0 && c.tokens > 0 && c.acceptance_per_mille <= 1000);
    let k = c.draft_len;
    let mut rng = SplitMix64::new(c.seed);
    // Per sequence: tokens emitted so far (the cache holds context + emitted).
    let mut emitted = vec![0u64; c.batch];
    let mut run = SpecRun::default();
    loop {
        let active: Vec<usize> = (0..c.batch).filter(|&i| emitted[i] < c.tokens).collect();
        if active.is_empty() {
            return run;
        }
        // The draft proposes k tokens: k decode steps over the active sequences.
        for j in 0..k {
            let work: Vec<SeqWork> = active
                .iter()
                .map(|&i| SeqWork {
                    context: c.context + emitted[i] + j,
                    tokens: 1,
                    samples: true,
                })
                .collect();
            run.draft_ns += timer.draft(&work, work.len() as u64);
        }
        // The target verifies: the newest confirmed token and the k proposals.
        let verified = if o.verify_without_newest { k.max(1) } else { k + 1 };
        let work: Vec<SeqWork> = active
            .iter()
            .map(|&i| SeqWork {
                context: c.context + emitted[i],
                tokens: verified,
                samples: true,
            })
            .collect();
        run.target_ns += timer.target(&work, verified * work.len() as u64);
        run.rounds += 1;
        for &i in &active {
            let mut accepted = 0;
            while accepted < k && rng.below(1000) < u64::from(c.acceptance_per_mille) {
                accepted += 1;
            }
            run.proposed += k;
            run.accepted += accepted;
            run.sequence_rounds += 1;
            // Tokens beyond the requested length are not counted.
            let gained = (accepted + 1).min(c.tokens - emitted[i]);
            emitted[i] += gained;
            run.emitted += gained;
        }
        run.total_ns = run.target_ns + run.draft_ns;
    }
}

pub fn simulate(c: &SpecConfig, timer: &dyn Timer) -> SpecRun {
    simulate_with(c, timer, Options::default())
}

/// Deliberate bug for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn simulate_planted(c: &SpecConfig, timer: &dyn Timer) -> SpecRun {
    simulate_with(
        c,
        timer,
        Options {
            verify_without_newest: true,
        },
    )
}

/// `(1 − α^(k+1)) ÷ (1 − α)`: the expected tokens per round and sequence
/// when the requested length is never the limit (k + 1 for α = 1).
pub fn expected_tokens_per_round(acceptance_per_mille: u32, draft_len: u64) -> f64 {
    let a = f64::from(acceptance_per_mille) / 1000.0;
    if acceptance_per_mille == 1000 {
        return (draft_len + 1) as f64;
    }
    let mut power = 1.0;
    for _ in 0..=draft_len {
        power *= a;
    }
    (1.0 - power) / (1.0 - a)
}

/// One cell of the acceptance × draft-length grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecCell {
    pub acceptance_per_mille: u32,
    pub draft_len: u64,
    pub run: SpecRun,
    /// Tokens per second over ordinary decoding's.
    pub speedup: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpecGrid {
    pub storage: Storage,
    pub batch: usize,
    pub baseline: SpecRun,
    /// One draft decode step over one target decode step, at the start.
    pub draft_cost_ratio: f64,
    /// The target's first ordinary decode step.
    pub target_step: Step,
    pub cells: Vec<SpecCell>,
}

#[allow(clippy::too_many_arguments)]
pub fn grid(
    target: &StepModel,
    draft: &StepModel,
    storage: Storage,
    batch: usize,
    context: u64,
    tokens: u64,
    acceptances: &[u32],
    draft_lens: &[u64],
    seed: u64,
) -> SpecGrid {
    let timer = ModelTimer { target, draft, storage };
    let config = |acceptance_per_mille, draft_len| SpecConfig {
        batch,
        context,
        tokens,
        draft_len,
        acceptance_per_mille,
        seed: seed ^ (u64::from(acceptance_per_mille) << 20) ^ (draft_len << 8) ^ batch as u64,
    };
    let baseline = simulate(&config(0, 0), &timer);
    let one = super::decode_work(batch as u64, context);
    let target_step = step(target, storage, &one, batch as u64);
    let cells = acceptances
        .iter()
        .flat_map(|&a| draft_lens.iter().map(move |&k| (a, k)))
        .map(|(a, k)| {
            let run = simulate(&config(a, k), &timer);
            SpecCell {
                acceptance_per_mille: a,
                draft_len: k,
                run,
                speedup: run.tokens_per_s() / baseline.tokens_per_s(),
            }
        })
        .collect();
    SpecGrid {
        storage,
        batch,
        baseline,
        draft_cost_ratio: step(draft, storage, &one, batch as u64).total_ns / target_step.total_ns,
        target_step,
        cells,
    }
}
