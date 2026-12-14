//! Planted R8 reader bugs, each caught by the independent Python files
//! (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::checkpoint::safetensors::{read_floats, read_planted, vector_check, SafetensorsMutation};

const VECTORS: &str = include_str!("vectors/safetensors.txt");

#[test]
fn the_unplanted_reader_passes() {
    assert!(vector_check(VECTORS, read_floats).is_ok());
}

/// Offsets taken from the start of the file instead of the data buffer.
#[test]
fn offsets_from_the_file_start_are_caught_by_the_python_files() {
    let e = vector_check(VECTORS, |b| read_planted(b, SafetensorsMutation::OffsetsFromFileStart)).unwrap_err();
    eprintln!("OffsetsFromFileStart: {e}");
}

/// BF16 decoded as FP16.
#[test]
fn bf16_decoded_as_fp16_is_caught_by_the_python_files() {
    let e = vector_check(VECTORS, |b| read_planted(b, SafetensorsMutation::Bf16AsF16)).unwrap_err();
    assert!(e.contains("values differ"), "{e}");
    // Files without a BF16 tensor still pass.
    let only_f32: String = VECTORS
        .lines()
        .filter(|l| l.split(' ').nth(1) == Some("f32"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(vector_check(&only_f32, |b| read_planted(b, SafetensorsMutation::Bf16AsF16)).is_ok());
}
