//! CLI. FROZEN — do not edit as part of autoresearch.
//!
//!   bootstrap gas <guest.wasm>   score the algorithm: deterministic wasm fuel (the SCORE)
//!   bootstrap eval               wall-clock cross-check against the fixed fixtures

use std::process::exit;

use bootstrap::harness::{eval, gasmeter};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("eval") => exit(eval::run()),
        Some("gas") => match args.get(2) {
            Some(path) => exit(gasmeter::run(path)),
            None => {
                eprintln!("usage: bootstrap gas <guest.wasm>");
                exit(2);
            }
        },
        _ => {
            eprintln!("usage:\n  bootstrap gas <guest.wasm>\n  bootstrap eval");
            exit(2);
        }
    }
}
