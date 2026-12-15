//! R11: bit counts and step times against an independent Python
//! reference and against R2's and R5's own code, the speculative-decoding
//! simulation against its closed form and hand-timed cases, and the
//! recorded study (results/r11-throughput.*).

use std::sync::OnceLock;

use fp_play_runtime::dataflow::experiment::run as run_dataflow;
use fp_play_runtime::dataflow::graph::Phase;
use fp_play_runtime::rng::SplitMix64;
use fp_play_runtime::serving::model::{DeviceConfig, ModelConfig};
use fp_play_runtime::serving::step_time::{SeqWork, StepTimer, StepWork};
use fp_play_runtime::throughput::report::{
    best_cell, break_even, run, to_json, to_markdown, ThroughputConfig, ThroughputResult,
};
use fp_play_runtime::throughput::speculative::{expected_tokens_per_round, simulate, SpecConfig, Timer};
use fp_play_runtime::throughput::{
    base_model, capacity_sequences, decode_work, kv_bits_per_token_per_device, roofline_table, step, weight_bits,
    Storage, Stored, WeightBits, STORAGES,
};

const VECTORS: &str = include_str!("vectors/throughput.txt");

fn stored(name: &str) -> Stored {
    Stored::ALL
        .into_iter()
        .find(|s| s.name() == name)
        .unwrap_or_else(|| panic!("unknown format {name}"))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

/// Compare with the Python reference; `bits` is `weight_bits` (or a
/// planted variant). Returns the records checked as (bits, step, spec).
pub fn vector_check(bits: impl Fn(&ModelConfig, Stored) -> WeightBits) -> Result<(usize, usize, usize), String> {
    let mut counts = (0, 0, 0);
    let eight_b = ModelConfig::EIGHT_B_CLASS;
    let base = base_model(eight_b, DeviceConfig::default(), 1)?;
    for line in VECTORS.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let int = |i: usize| f[i].parse::<u64>().map_err(|_| format!("bad integer in `{line}`"));
        let float = |i: usize| f[i].parse::<f64>().map_err(|_| format!("bad float in `{line}`"));
        match f.first().copied() {
            Some("bits") => {
                let m = ModelConfig {
                    hidden: int(2)?,
                    layers: int(3)?,
                    q_heads: int(4)?,
                    kv_heads: int(5)?,
                    head_dim: int(6)?,
                    ffn: int(7)?,
                    vocab: int(8)?,
                    ..eight_b
                };
                let s = stored(f[1]);
                let w = bits(&m, s);
                let got = [
                    w.stored,
                    w.moved,
                    w.layer_matrices,
                    kv_bits_per_token_per_device(&m, s, 1),
                    kv_bits_per_token_per_device(&m, s, 2),
                ];
                let want = [int(9)?, int(10)?, int(11)?, int(12)?, int(13)?];
                if got != want {
                    return Err(format!(
                        "bits {} hidden {}: got {got:?}, expected {want:?}",
                        f[1], m.hidden
                    ));
                }
                counts.0 += 1;
            }
            Some("step") => {
                let storage = Storage {
                    weights: stored(f[1]),
                    kv: stored(f[2]),
                };
                let work = vec![
                    SeqWork {
                        context: int(4)?,
                        tokens: int(5)?,
                        samples: true,
                    };
                    int(3)? as usize
                ];
                let got = step(&base, storage, &work, int(6)?);
                if !close(got.flops_ns, float(7)?) || !close(got.memory_ns, float(8)?) {
                    return Err(format!(
                        "step `{}`: got {} and {}",
                        &line[..40],
                        got.flops_ns,
                        got.memory_ns
                    ));
                }
                counts.1 += 1;
            }
            Some("spec") => {
                let got = expected_tokens_per_round(int(1)? as u32, int(2)?);
                if !close(got, float(3)?) {
                    return Err(format!("spec {} {}: got {got}", f[1], f[2]));
                }
                counts.2 += 1;
            }
            _ => {}
        }
    }
    Ok(counts)
}

#[test]
fn bit_counts_and_step_times_match_the_python_reference() {
    assert_eq!(vector_check(weight_bits).unwrap(), (16, 42, 48));
}

/// Bit counts of matrices small enough to count by hand.
#[test]
fn bit_counts_of_hand_cases() {
    // 3 rows of 40 columns: 120 elements; MXFP4 has 2 blocks per row
    // (32 + 8), NVFP4 has 3 (16 + 16 + 8).
    assert_eq!(Stored::Bf16.matrix_bits(3, 40), 16 * 120);
    assert_eq!(Stored::Fp8E4M3.matrix_bits(3, 40), 8 * 120 + 3 * 32);
    assert_eq!(Stored::Mxfp4.matrix_bits(3, 40), 4 * 120 + 3 * 2 * 8);
    assert_eq!(Stored::Nvfp4.matrix_bits(3, 40), 4 * 120 + 3 * 3 * 8 + 32);
    // 8 heads of 128: 1024 values per token.
    assert_eq!(Stored::Mxfp4.kv_bits(8, 128), 4 * 1024 + 32 * 8);
    assert_eq!(Stored::Nvfp4.kv_bits(8, 128), 4 * 1024 + 64 * 8 + 32);
    assert_eq!(Stored::Fp8E4M3.kv_bits(8, 128), 8 * 1024 + 8 * 32);
    // BF16 is R2's two bytes per element everywhere.
    let m = ModelConfig::EIGHT_B_CLASS;
    let w = weight_bits(&m, Stored::Bf16);
    assert_eq!(w.stored, 16 * m.params());
    assert_eq!(w.moved, 16 * (m.params() - m.vocab * m.hidden));
    for world in [1, 2, 4, 8] {
        assert_eq!(
            kv_bits_per_token_per_device(&m, Stored::Bf16, world),
            8 * m.kv_bytes_per_token_per_device(world)
        );
    }
    // Fewer bits, more sequences.
    let d = DeviceConfig::default();
    let seqs: Vec<u64> = STORAGES
        .iter()
        .map(|&s| capacity_sequences(&m, &d, 1, s, 8192))
        .collect();
    assert!(seqs[0] < seqs[1] && seqs[1] < seqs[3] && seqs[3] < seqs[2], "{seqs:?}");
}

/// At BF16 the step time is R2's own, for any work and tensor-parallel size.
#[test]
fn bf16_step_time_is_r2s() {
    let mut rng = SplitMix64::new(0xb001);
    for world in [1u64, 2, 4] {
        let base = base_model(ModelConfig::EIGHT_B_CLASS, DeviceConfig::default(), world).unwrap();
        for _ in 0..40 {
            let seqs: Vec<SeqWork> = (0..1 + rng.below(40))
                .map(|_| SeqWork {
                    context: rng.below(9000),
                    tokens: 1 + rng.below(6),
                    samples: rng.below(3) > 0,
                })
                .collect();
            let sampled = seqs.iter().filter(|s| s.samples).count() as u64;
            let want = base.time(&StepWork {
                seqs: seqs.clone(),
                cow_blocks: 0,
                swap_blocks: 0,
            });
            let got = step(&base, Storage::uniform(Stored::Bf16), &seqs, sampled);
            assert_eq!(got.flops_ns.max(got.memory_ns), want.compute_ns);
            assert_eq!(got.comm_ns, want.comm_ns);
            assert_eq!(got.total_ns.round() as u64, want.total_ns);
        }
    }
}

/// At BF16 the roofline bound is R5's own for the shapes R5 records.
#[test]
fn bf16_roofline_is_r5s() {
    let r5 = run_dataflow(&Default::default());
    let machine = &r5.config.machines[0];
    let model = ModelConfig::EIGHT_B_CLASS;
    let mut checked = 0;
    for phase in &r5.config.phases {
        if let Phase::Decode { batch, context } = *phase {
            let row = &roofline_table(&model, machine, &[(batch, context)])[0];
            let run = r5.run(0, *phase).unwrap();
            assert_eq!(row.bounds[0].cycles(), run.roofline_cycles(machine), "{}", phase.name());
            assert_eq!(row.simulated_bf16_cycles, run.timing.cycles());
            // Fewer stored bits never raise the bound.
            for b in &row.bounds[1..4] {
                assert!(b.cycles() <= row.bounds[0].cycles() && b.hbm_bytes < row.bounds[0].hbm_bytes);
                assert_eq!(b.compute_cycles, row.bounds[0].compute_cycles);
            }
            checked += 1;
        }
    }
    assert!(checked >= 3);
}

/// A timer that charges per token, so times can be worked out by hand.
pub struct Linear {
    target_per_token: f64,
    draft_per_token: f64,
}

impl Timer for Linear {
    fn target(&self, work: &[SeqWork], _: u64) -> f64 {
        self.target_per_token * work.iter().map(|s| s.tokens).sum::<u64>() as f64
    }

    fn draft(&self, work: &[SeqWork], _: u64) -> f64 {
        self.draft_per_token * work.iter().map(|s| s.tokens).sum::<u64>() as f64
    }
}

pub const HAND: Linear = Linear {
    target_per_token: 10.0,
    draft_per_token: 1.0,
};

/// The hand-timed check, on `simulate` (or a planted variant).
pub fn hand_timed_check(
    sim: impl Fn(&SpecConfig, &dyn Timer) -> fp_play_runtime::throughput::speculative::SpecRun,
) -> Result<(), String> {
    let config = |k, a| SpecConfig {
        batch: 1,
        context: 100,
        tokens: 60,
        draft_len: k,
        acceptance_per_mille: a,
        seed: 7,
    };
    // Ordinary decoding: 60 target steps of one token.
    let plain = sim(&config(0, 0), &HAND);
    if (plain.total_ns, plain.rounds, plain.emitted) != (600.0, 60, 60) {
        return Err(format!("ordinary decoding: {plain:?}"));
    }
    // Every proposal accepted, k = 4: 5 tokens per round, 12 rounds, each 4
    // draft tokens and one target step of 5 tokens: 12 × (4 + 50).
    let all = sim(&config(4, 1000), &HAND);
    if (all.total_ns, all.rounds, all.accepted) != (648.0, 12, 48) {
        return Err(format!("always accepted: {all:?}"));
    }
    // Every proposal rejected, k = 4: one token per round, 60 rounds of 54.
    let none = sim(&config(4, 0), &HAND);
    if (none.total_ns, none.rounds, none.accepted) != (3240.0, 60, 0) {
        return Err(format!("always rejected: {none:?}"));
    }
    Ok(())
}

#[test]
fn speculative_decoding_matches_hand_timed_cases() {
    hand_timed_check(simulate).unwrap();
}

#[test]
fn speculative_rounds_follow_the_closed_form() {
    for (a, k) in [(500u32, 2u64), (800, 4), (900, 8), (950, 1)] {
        let c = SpecConfig {
            batch: 8,
            context: 16,
            tokens: 40_000,
            draft_len: k,
            acceptance_per_mille: a,
            seed: 0xb002 + u64::from(a),
        };
        let run = simulate(&c, &HAND);
        let expected = expected_tokens_per_round(a, k);
        // A round's token count lies in 1 … k + 1: its standard deviation is
        // below (k + 1) / 2, so the mean of n rounds is within 5 of those / sqrt(n).
        let bound = 5.0 * (k + 1) as f64 / 2.0 / (run.sequence_rounds as f64).sqrt();
        let got = run.tokens_per_sequence_round();
        assert!((got - expected).abs() < bound, "α {a} k {k}: {got} against {expected}");
        assert_eq!(run.emitted, 8 * 40_000);
        assert_eq!(run.proposed, k * run.sequence_rounds);
        assert_eq!(simulate(&c, &HAND), run, "a seed fixes the run");
    }
}

/// A sequence that finishes drops out of the batch; contexts grow.
#[test]
fn finished_sequences_leave_the_batch() {
    let base = base_model(ModelConfig::EIGHT_B_CLASS, DeviceConfig::default(), 1).unwrap();
    let work = decode_work(3, 500);
    assert_eq!(work.len(), 3);
    assert!(work.iter().all(|s| s.context == 500 && s.tokens == 1));
    let one = step(&base, STORAGES[0], &decode_work(1, 500), 1);
    let three = step(&base, STORAGES[0], &work, 3);
    assert!(three.total_ns > one.total_ns && three.total_ns < 3.0 * one.total_ns);
    let c = SpecConfig {
        batch: 4,
        context: 10,
        tokens: 9,
        draft_len: 2,
        acceptance_per_mille: 600,
        seed: 3,
    };
    let run = simulate(&c, &HAND);
    assert_eq!(run.emitted, 36);
    assert!(run.sequence_rounds >= 4 * 3 && run.sequence_rounds <= 4 * 9);
    assert!(run.rounds <= 9);
}

fn result() -> &'static ThroughputResult {
    static R: OnceLock<ThroughputResult> = OnceLock::new();
    R.get_or_init(|| run(&ThroughputConfig::default()).unwrap())
}

#[test]
fn recorded_artifact_is_current() {
    let command = "fp-play-runtime experiment --out results";
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    let recorded_json = std::fs::read_to_string(format!("{dir}/r11-throughput.json"))
        .expect("results/r11-throughput.json missing: run `cargo run --release -- experiment --out results`");
    let recorded_md = std::fs::read_to_string(format!("{dir}/r11-throughput.md")).unwrap();
    assert!(
        to_json(result(), command).to_pretty() == recorded_json,
        "results/r11-throughput.json is stale; re-run the documented command"
    );
    assert!(
        to_markdown(result(), command) == recorded_md,
        "results/r11-throughput.md is stale; re-run the documented command"
    );
}

/// The claims the generated sentences make.
#[test]
fn the_study_supports_its_sentences() {
    let r = result();
    let c = &r.config;
    assert_eq!(r.decode.len(), c.worlds.len() * c.batches.len() * c.contexts.len());
    assert_eq!(r.speculative.len(), c.spec_storages.len() * c.spec_batches.len());
    for row in &r.decode {
        // Fewer bits never slow a step, and never speed up its FLOPs.
        for i in 1..4 {
            assert!(row.steps[i].total_ns <= row.steps[0].total_ns);
            assert_eq!(row.steps[i].flops_ns, row.steps[0].flops_ns);
            assert!(row.steps[i].memory_ns < row.steps[0].memory_ns);
        }
        assert_eq!(row.steps[0].comm_ns == 0.0, row.world == 1);
    }
    // Batch 1 at P = 1 is memory-bound in every storage.
    let small = r.decode.iter().find(|x| x.world == 1 && x.batch == 1).unwrap();
    assert!(small.steps.iter().all(|s| s.memory_bound()));
    for g in &r.speculative {
        assert!(g.draft_cost_ratio > 0.0 && g.draft_cost_ratio < 1.0);
        assert_eq!(g.cells.len(), c.spec_acceptances.len() * c.spec_draft_lens.len());
        for cell in &g.cells {
            assert_eq!(cell.run.emitted, g.batch as u64 * c.spec_tokens);
        }
        // With one draft length, a higher acceptance is never slower by
        // more than sampling noise; the best cell is at the top acceptance.
        let best = best_cell(g);
        assert_eq!(best.acceptance_per_mille, *c.spec_acceptances.last().unwrap());
        let _ = break_even(g);
    }
}
