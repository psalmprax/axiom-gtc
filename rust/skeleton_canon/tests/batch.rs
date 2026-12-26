//! The batch mode of section 7, through the `skeleton-canon` binary itself. The expected
//! digests below were computed outside this crate (with the system's `sha256sum` on the
//! canonical bytes), so they also check the hand-written SHA-256.

use std::io::Write;
use std::process::{Command, Stdio};

fn run(stdin_text: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_skeleton-canon"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start skeleton-canon");
    let mut stdin = child.stdin.take().unwrap();
    let data = stdin_text.to_string();
    let writer = std::thread::spawn(move || stdin.write_all(data.as_bytes()).unwrap());
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(out.status.success(), "exit status {:?}", out.status);
    String::from_utf8(out.stdout).unwrap()
}

/// (input hex, expected output line) for the six worked examples of section 8.
const WORKED: [(&str, &str); 6] = [
    (
        // WE1: SKEL1 02 02 "2/1*x0^1|3/1*x1^1"
        "534b454c310202322f312a78305e317c332f312a78315e31",
        "534b454c310202312f312a78305e317c322f332a78315e31\t\
         062bdb24e7a0260b67ce93648206509cea86f0257a4958972c62d27c4d644b6c\t2\t1,0\t3/1",
    ),
    (
        // WE2: SKEL1 01 02 "E0:2/1*x0^1|-1/1*x0^1*x1^1;E1:-3/1*x1^1|1/1*x0^1*x1^1"
        "534b454c31010245303a322f312a78305e317c2d312f312a78305e312a78315e313b45313a2d332f312a78315e317c312f312a78305e312a78315e31",
        "534b454c31010245303a312f312a78305e317c2d312f322a78305e312a78315e313b45313a312f322a78305e312a78315e317c2d332f322a78315e31\t\
         2e34cbf0c58dfd8c23b0acc541a7da51cb1c8b38e16d68b3506325d5d6e5eab0\t2\t0,1\t2/1",
    ),
    (
        // WE3: SKEL1 02 01 "4/1*x0^2|-2/1"
        "534b454c310201342f312a78305e327c2d322f31",
        "534b454c310201312f317c2d322f312a78305e32\t\
         51183db62832a34c98d56a2a6d84a9388910a32030716d349d85577b78fc7f8f\t1\t0\t-2/1",
    ),
    (
        // WE4: SKEL1 05 02 "0,0,1,1"
        "534b454c310502302c302c312c31",
        "534b454c310502302c302c312c31\t\
         796642c6c82639a2b24b52edd0a2b0750a95bf9bd812b19b83fab8216b0e8dac\t1\t0,1\t1/1",
    ),
    (
        // WE5: SKEL1 04 02 "-1/1,0/1<=0/1;0/1,-1/1<=0/1;2/1,4/1<=8/1"
        "534b454c3104022d312f312c302f313c3d302f313b302f312c2d312f313c3d302f313b322f312c342f313c3d382f31",
        "534b454c3104022d312f312c302f313c3d302f313b302f312c2d312f313c3d302f313b312f312c312f323c3d322f31\t\
         cb2375bc7e4c0bd52720ef09a1074390bfe710317a1a311f44d4496f7f5b8503\t2\t1,0\t1/1",
    ),
    (
        // WE6: SKEL1 03 02 "2/1*x0^1|1/1*x1^2"
        "534b454c310302322f312a78305e317c312f312a78315e32",
        "534b454c310302312f312a78305e317c312f322a78315e32\t\
         3d70695630ecead7a31839e386dac38d55dec26575b151228aa12ade297c120e\t2\t0,1\t1/1",
    ),
];

#[test]
fn worked_examples_through_the_binary() {
    let input: String = WORKED.iter().map(|(i, _)| format!("{}\n", i)).collect();
    let output = run(&input);
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), WORKED.len());
    for ((_, want), got) in WORKED.iter().zip(lines) {
        assert_eq!(got, *want);
    }
}

#[test]
fn one_output_line_per_input_line_with_errors_in_place() {
    let we1 = WORKED[0].0;
    let input = format!(
        "zz\n\n{}\n{}\n0\n534b454c310200\n534b454c3102092f\n{}",
        we1.to_uppercase(),
        we1,
        we1 // the last line has no newline
    );
    let output = run(&input);
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), 8, "{:?}", lines);
    assert!(lines[0].starts_with("ERROR\t"), "not hex");
    assert!(lines[1].starts_with("ERROR\t"), "empty line = zero bytes, shorter than the header");
    assert!(lines[2].starts_with("ERROR\t"), "uppercase hex is refused");
    assert_eq!(lines[3], WORKED[0].1);
    assert!(lines[4].starts_with("ERROR\t"), "odd length");
    assert!(lines[5].starts_with("ERROR\t"), "n = 0");
    assert!(lines[6].starts_with("ERROR\t"), "n = 9");
    assert_eq!(lines[7], WORKED[0].1);
    for line in &lines {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields[0] == "ERROR" {
            assert_eq!(fields.len(), 2);
        } else {
            assert_eq!(fields.len(), 5);
        }
    }
}

#[test]
fn no_input_no_output() {
    assert_eq!(run(""), "");
}

#[test]
fn batch_line_matches_the_library() {
    for (input, want) in WORKED {
        assert_eq!(skeleton_canon::batch_line(input.as_bytes()), want);
    }
}
