#!/usr/bin/env bash
# Builds the client for web browsers into the Python package. It needs the Rust target wasm32-unknown-unknown and
# wasm-bindgen-cli, in the version of the wasm-bindgen crate in Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --release --locked --target wasm32-unknown-unknown -p ckksml-engine-wasm
wasm-bindgen --target web --no-typescript --out-dir python/ckksml_engine/web \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/ckksml_engine_wasm.wasm"
ls -l python/ckksml_engine/web
