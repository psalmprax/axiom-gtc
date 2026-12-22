//! The six worked examples of section 8, reproduced exactly: canonical bytes (header included,
//! typed here a second time, as section 1 rule 4 asks), the bodies under each sigma, the first
//! difference offsets, orbit sizes and explain's sigma and lambda.

use skeleton_canon as sc;

// The header and kind bytes, typed by hand a second time from section 5's table.
const MAGIC: &[u8] = b"SKEL1";
const VF: u8 = 1;
const PI: u8 = 2;
const IF: u8 = 3;
const PH: u8 = 4;
const OT: u8 = 5;

fn bytes(kind: u8, n: u8, body: &str) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    v.push(kind);
    v.push(n);
    v.extend_from_slice(body.as_bytes());
    v
}

fn under(input: &[u8], sigma: &[usize]) -> (String, String) {
    let (body, lambda) = sc::body_under(input, sigma).unwrap();
    (String::from_utf8(body).unwrap(), lambda.to_string())
}

fn first_difference(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()))
}

#[test]
fn we1_pi_2x0_plus_3x1() {
    let x = bytes(PI, 2, "2/1*x0^1|3/1*x1^1");
    let (id, lam_id) = under(&x, &[0, 1]);
    let (sw, lam_sw) = under(&x, &[1, 0]);
    assert_eq!(id, "1/1*x0^1|3/2*x1^1");
    assert_eq!(lam_id, "2/1");
    assert_eq!(sw, "1/1*x0^1|2/3*x1^1");
    assert_eq!(lam_sw, "3/1");
    assert_eq!(first_difference(&id, &sw), 9);
    assert_eq!(&id[9..10], "3");
    assert_eq!(&sw[9..10], "2");
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(PI, 2, "1/1*x0^1|2/3*x1^1"));
    assert_eq!(a.orbit_size, 2);
    assert_eq!(a.sigma, vec![1, 0]);
    assert_eq!(a.lambda.to_string(), "3/1");
    // "The input 3x0 + 2x1 gives the same body, as it must."
    assert_eq!(sc::canonicalize(&bytes(PI, 2, "3/1*x0^1|2/1*x1^1")).unwrap(), a.canonical);
}

#[test]
fn we2_vf_lotka_volterra_shape() {
    let x = bytes(VF, 2, "E0:2/1*x0^1|-1/1*x0^1*x1^1;E1:-3/1*x1^1|1/1*x0^1*x1^1");
    let (id, lam_id) = under(&x, &[0, 1]);
    let (sw, lam_sw) = under(&x, &[1, 0]);
    assert_eq!(id, "E0:1/1*x0^1|-1/2*x0^1*x1^1;E1:1/2*x0^1*x1^1|-3/2*x1^1");
    assert_eq!(lam_id, "2/1");
    assert_eq!(sw, "E0:1/1*x0^1|-1/3*x0^1*x1^1;E1:1/3*x0^1*x1^1|-2/3*x1^1");
    assert_eq!(lam_sw, "-3/1");
    assert_eq!(first_difference(&id, &sw), 15);
    assert_eq!(&id[15..16], "2");
    assert_eq!(&sw[15..16], "3");
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(VF, 2, "E0:1/1*x0^1|-1/2*x0^1*x1^1;E1:1/2*x0^1*x1^1|-3/2*x1^1"));
    assert_eq!(a.orbit_size, 2);
    // Not stated in section 8 but implied (the identity wins, with lambda = 2):
    assert_eq!(a.sigma, vec![0, 1]);
    assert_eq!(a.lambda.to_string(), "2/1");
}

#[test]
fn we3_pi_degenerate_constant_first() {
    let x = bytes(PI, 1, "4/1*x0^2|-2/1");
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(PI, 1, "1/1|-2/1*x0^2"));
    assert_eq!(a.orbit_size, 1);
    assert_eq!(a.lambda.to_string(), "-2/1");
    assert_eq!(a.sigma, vec![0]);
}

#[test]
fn we4_ot_left_zero_semigroup() {
    let x = bytes(OT, 2, "0,0,1,1");
    let (id, _) = under(&x, &[0, 1]);
    let (sw, _) = under(&x, &[1, 0]);
    assert_eq!(id, "0,0,1,1");
    assert_eq!(sw, "0,0,1,1"); // the swap is an automorphism
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(OT, 2, "0,0,1,1"));
    assert_eq!(a.orbit_size, 1);
    // Implied: both sigma give the body; the lexicographically smallest is the identity.
    assert_eq!(a.sigma, vec![0, 1]);
    assert_eq!(a.lambda.to_string(), "1/1");
}

#[test]
fn we5_ph_triangle() {
    let x = bytes(PH, 2, "-1/1,0/1<=0/1;0/1,-1/1<=0/1;2/1,4/1<=8/1");
    let (id, _) = under(&x, &[0, 1]);
    let (sw, _) = under(&x, &[1, 0]);
    assert_eq!(id, "-1/1,0/1<=0/1;0/1,-1/1<=0/1;1/1,2/1<=4/1");
    assert!(sw.contains("1/1,1/2<=2/1"));
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(PH, 2, "-1/1,0/1<=0/1;0/1,-1/1<=0/1;1/1,1/2<=2/1"));
    assert_eq!(a.orbit_size, 2);
    // Implied: only the swap gives the smallest body.
    assert_eq!(a.sigma, vec![1, 0]);
    assert_eq!(a.lambda.to_string(), "1/1");
}

#[test]
fn we6_if_span_of_one_generator() {
    let x = bytes(IF, 2, "2/1*x0^1|1/1*x1^2");
    let (id, _) = under(&x, &[0, 1]);
    let (sw, _) = under(&x, &[1, 0]);
    assert_eq!(id, "1/1*x0^1|1/2*x1^2");
    assert_eq!(sw, "1/1*x0^2|2/1*x1^1");
    assert_eq!(first_difference(&id, &sw), 7);
    let a = sc::analyze(&x).unwrap();
    assert_eq!(a.canonical, bytes(IF, 2, "1/1*x0^1|1/2*x1^2"));
    // Not stated in section 8 but implied (two different bodies; the identity wins):
    assert_eq!(a.orbit_size, 2);
    assert_eq!(a.sigma, vec![0, 1]);
    assert_eq!(a.lambda.to_string(), "1/1");
}

/// Prints the six canonical forms (run with `--nocapture` to see them).
#[test]
fn print_worked_example_forms() {
    let cases = [
        ("WE1", bytes(PI, 2, "2/1*x0^1|3/1*x1^1")),
        ("WE2", bytes(VF, 2, "E0:2/1*x0^1|-1/1*x0^1*x1^1;E1:-3/1*x1^1|1/1*x0^1*x1^1")),
        ("WE3", bytes(PI, 1, "4/1*x0^2|-2/1")),
        ("WE4", bytes(OT, 2, "0,0,1,1")),
        ("WE5", bytes(PH, 2, "-1/1,0/1<=0/1;0/1,-1/1<=0/1;2/1,4/1<=8/1")),
        ("WE6", bytes(IF, 2, "2/1*x0^1|1/1*x1^2")),
    ];
    for (name, x) in cases {
        let a = sc::analyze(&x).unwrap();
        let sigma: Vec<String> = a.sigma.iter().map(|s| s.to_string()).collect();
        println!(
            "{} body {} | orbit {} | sigma {} | lambda {}",
            name,
            String::from_utf8_lossy(&a.canonical[7..]),
            a.orbit_size,
            sigma.join(","),
            a.lambda
        );
    }
}

// ---- Further hand-checked examples of my own (not from section 8). ----

/// Byte order, not numeric order, on monomial keys: x0^1*x1^1 < x0^10 < x0^2.
#[test]
fn monomial_order_is_byte_order() {
    let x = bytes(PI, 2, "1/1*x0^2|1/1*x0^10|1/1*x0^1*x1^1");
    let (id, _) = under(&x, &[0, 1]);
    assert_eq!(id, "1/1*x0^1*x1^1|1/1*x0^10|1/1*x0^2");
    let (sw, _) = under(&x, &[1, 0]);
    assert_eq!(sw, "1/1*x0^1*x1^1|1/1*x1^10|1/1*x1^2");
    assert_eq!(sc::canonicalize(&x).unwrap(), bytes(PI, 2, "1/1*x0^1*x1^1|1/1*x0^10|1/1*x0^2"));
}

/// Exponents and coefficients of any size are carried exactly.
#[test]
fn unbounded_numbers() {
    let x = bytes(PI, 1, "-246913578024691357802469135780/2*x0^123456789012345678901234567890|3/1");
    let a = sc::analyze(&x).unwrap();
    assert_eq!(
        String::from_utf8(a.canonical[7..].to_vec()).unwrap(),
        "1/1|-41152263004115226300411522630/1*x0^123456789012345678901234567890"
    );
    assert_eq!(a.lambda.to_string(), "3/1");
}

/// All-zero systems: nothing is divided; lambda is reported as 1/1.
#[test]
fn zero_systems() {
    let a = sc::analyze(&bytes(VF, 3, "E2:;E0:0/5*x1^1;E1:")).unwrap();
    assert_eq!(a.canonical, bytes(VF, 3, "E0:;E1:;E2:"));
    assert_eq!((a.orbit_size, a.lambda.to_string()), (1, "1/1".to_string()));
    let a = sc::analyze(&bytes(PI, 2, "")).unwrap();
    assert_eq!(a.canonical, bytes(PI, 2, ""));
    assert_eq!((a.orbit_size, a.lambda.to_string()), (1, "1/1".to_string()));
    let a = sc::analyze(&bytes(IF, 2, ";1/1*x0^1|-1/1*x0^1")).unwrap();
    assert_eq!(a.canonical, bytes(IF, 2, ""));
    let a = sc::analyze(&bytes(PH, 2, "")).unwrap();
    assert_eq!(a.canonical, bytes(PH, 2, ""));
    assert_eq!(a.sigma, vec![0, 1]);
}

/// Equal bodies of different kinds never give equal bytes (the header keeps them apart).
#[test]
fn header_separates_kinds() {
    let pi = sc::canonicalize(&bytes(PI, 1, "")).unwrap();
    let iff = sc::canonicalize(&bytes(IF, 1, "")).unwrap();
    let ph = sc::canonicalize(&bytes(PH, 1, "")).unwrap();
    assert_eq!(&pi[7..], &iff[7..]);
    assert_ne!(pi, iff);
    assert_ne!(iff, ph);
    assert_ne!(sc::canonical_sha(&bytes(PI, 1, "")).unwrap(), sc::canonical_sha(&bytes(IF, 1, "")).unwrap());
}

/// A same-body, different-lambda tie: x0 - x1 under the swap is -(x0 - x1). Explain reports the
/// identity (lexicographically smallest) and its lambda 1/1, not the swap's -1/1.
#[test]
fn explain_takes_lambda_of_the_smallest_sigma() {
    let x = bytes(PI, 2, "1/1*x0^1|-1/1*x1^1");
    assert_eq!(under(&x, &[0, 1]), ("1/1*x0^1|-1/1*x1^1".to_string(), "1/1".to_string()));
    assert_eq!(under(&x, &[1, 0]), ("1/1*x0^1|-1/1*x1^1".to_string(), "-1/1".to_string()));
    let a = sc::analyze(&x).unwrap();
    assert_eq!((a.orbit_size, a.sigma.clone(), a.lambda.to_string()), (1, vec![0, 1], "1/1".to_string()));
}
