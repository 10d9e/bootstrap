#!/usr/bin/env bash
# Deterministic scoring: build the crate as a wasm gas guest (+simd128, pinned toolchain)
# and meter wasmtime fuel for one bootstrap. SCORE = fuel consumed — bit-for-bit
# reproducible on every machine, unlike wall-clock.
# FROZEN — do not edit as part of autoresearch.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== build gas guest (wasm32-unknown-unknown, +simd128, pinned toolchain) =="
cargo build --lib --release --target wasm32-unknown-unknown --quiet

echo "== build gas meter host =="
cargo build --release --bin bootstrap --quiet

echo "== gas score (deterministic wasm fuel; lower is better) =="
./target/release/bootstrap gas target/wasm32-unknown-unknown/release/bootstrap.wasm
