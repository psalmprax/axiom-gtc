//! `skeleton-canon`: batch mode of section 7.
//!
//! Reads one input per line on standard input, as lowercase hexadecimal of its bytes, and
//! writes one line per input: `hex(canonical bytes) TAB hex(digest) TAB orbit size TAB sigma
//! (comma-separated) TAB lambda`, or `ERROR TAB <reason>` for invalid input. Every input line,
//! including an empty one, gets exactly one output line, flushed at once so that a harness may
//! also talk to it one line at a time.

use std::io::{self, BufRead, Write};
use std::panic;

fn main() {
    // A panic would be a bug; report it on its own output line so the lines stay aligned.
    panic::set_hook(Box::new(|info| {
        eprintln!("skeleton-canon: internal error: {}", info);
    }));
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().split(b'\n') {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("skeleton-canon: cannot read standard input: {}", e);
                std::process::exit(2);
            }
        };
        let text = panic::catch_unwind(|| skeleton_canon::batch_line(&line))
            .unwrap_or_else(|_| "ERROR\tinternal error (a bug in skeleton-canon)".to_string());
        if writeln!(out, "{}", text).and_then(|_| out.flush()).is_err() {
            // The reader went away; nothing more can be delivered.
            std::process::exit(1);
        }
    }
}
