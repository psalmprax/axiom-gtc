//! Section 6: invalid input returns an error (never a form) from every entry point, and the
//! looseness section 6 allows is accepted.

use skeleton_canon as sc;

fn bytes(kind: u8, n: u8, body: &str) -> Vec<u8> {
    let mut v = b"SKEL1".to_vec();
    v.push(kind);
    v.push(n);
    v.extend_from_slice(body.as_bytes());
    v
}

#[track_caller]
fn rejects(input: &[u8]) {
    let shown = String::from_utf8_lossy(input).to_string();
    assert!(sc::canonicalize(input).is_err(), "canonicalize accepted {:?}", shown);
    assert!(sc::orbit_size(input).is_err(), "orbit_size accepted {:?}", shown);
    assert!(sc::canonical_sha(input).is_err(), "canonical_sha accepted {:?}", shown);
    assert!(sc::explain(input).is_err(), "explain accepted {:?}", shown);
    let line = sc::batch_line(sc::hex::encode(input).as_bytes());
    assert!(line.starts_with("ERROR\t"), "batch accepted {:?}: {}", shown, line);
    assert!(!line[6..].contains('\t') && !line.contains('\n'));
}

#[track_caller]
fn accepts(input: &[u8]) -> Vec<u8> {
    match sc::canonicalize(input) {
        Ok(c) => c,
        Err(e) => panic!("refused {:?}: {}", String::from_utf8_lossy(input), e),
    }
}

#[test]
fn bad_header() {
    rejects(b"");
    rejects(b"SKEL1");
    rejects(b"SKEL1\x02");
    rejects(b"SKEL2\x02\x011/1");
    rejects(b"skel1\x02\x011/1");
    rejects(b"SKEL\x02\x011/1");
    rejects(b"XSKEL1\x02\x011/1");
    rejects(b"SKEL1\x00\x011/1"); // kind 0
    rejects(b"SKEL1\x06\x011/1"); // kind 6
    rejects(b"SKEL12\x011/1"); // kind written as the ASCII digit '2'
    rejects(b"SKEL1\x022" as &[u8]); // n written as the ASCII digit '2' (50)
}

#[test]
fn n_zero_and_nine() {
    rejects(&bytes(2, 0, ""));
    rejects(&bytes(2, 0, "1/1"));
    rejects(&bytes(2, 9, "1/1"));
    rejects(&bytes(5, 9, &vec!["0"; 81].join(",")));
    rejects(&bytes(1, 9, &(0..9).map(|i| format!("E{}:", i)).collect::<Vec<_>>().join(";")));
    rejects(&bytes(2, 255, "1/1"));
    // the edges that are allowed
    accepts(&bytes(2, 1, "1/1"));
    accepts(&bytes(2, 8, "1/1*x7^1"));
}

#[test]
fn duplicate_or_missing_equation_index() {
    rejects(&bytes(1, 2, "E0:1/1*x0^1;E0:1/1*x1^1"));
    rejects(&bytes(1, 2, "E1:;E1:"));
    rejects(&bytes(1, 2, "E0:1/1*x0^1")); // one equation missing
    rejects(&bytes(1, 2, "E0:;E1:;E2:")); // one too many
    rejects(&bytes(1, 2, "E0:;E2:")); // index >= n
    rejects(&bytes(1, 2, "E0:;E01:")); // leading zero
    rejects(&bytes(1, 2, "E0:;1:")); // no E
    rejects(&bytes(1, 2, "E0:;E1")); // no ':'
    rejects(&bytes(1, 2, "E0:;E:")); // no index
    rejects(&bytes(1, 2, "E0:;E-1:"));
    rejects(&bytes(1, 1, "")); // VF needs E0:
    rejects(&bytes(1, 1, "E0:;"));
    rejects(&bytes(1, 1, " E0:"));
}

#[test]
fn variable_index_out_of_range() {
    rejects(&bytes(2, 2, "1/1*x2^1"));
    rejects(&bytes(2, 1, "1/1*x1^1"));
    rejects(&bytes(2, 8, "1/1*x8^1"));
    rejects(&bytes(2, 2, "1/1*x0^1|0/1*x5^1")); // even in a term that would be dropped
    rejects(&bytes(1, 2, "E0:1/1*x2^1;E1:"));
    rejects(&bytes(3, 2, "1/1*x0^1;1/1*x3^1"));
    rejects(&bytes(2, 2, "1/1*x99999999999999999999999^1"));
}

#[test]
fn ph_row_with_all_zero_coefficients() {
    rejects(&bytes(4, 2, "0/1,0/1<=1/1"));
    rejects(&bytes(4, 2, "0/1,0/1<=0/1"));
    rejects(&bytes(4, 2, "1/1,0/1<=1/1;0/7,0/3<=-1/1"));
    rejects(&bytes(4, 1, "0/1<=5/1"));
}

#[test]
fn ot_entry_out_of_range() {
    rejects(&bytes(5, 2, "0,0,1,2"));
    rejects(&bytes(5, 1, "1"));
    rejects(&bytes(5, 3, "0,1,2,0,1,2,0,1,3"));
    rejects(&bytes(5, 2, "0,0,1,99999999999999999999999"));
}

#[test]
fn q_zero() {
    rejects(&bytes(2, 1, "1/0"));
    rejects(&bytes(2, 1, "0/0"));
    rejects(&bytes(2, 1, "1/1*x0^1|3/0*x0^2"));
    rejects(&bytes(1, 1, "E0:-2/0"));
    rejects(&bytes(3, 1, "1/1;2/0"));
    rejects(&bytes(4, 2, "1/0,1/1<=1/1"));
    rejects(&bytes(4, 2, "1/1,1/1<=1/0"));
}

#[test]
fn malformed_coefficients() {
    for c in [
        "+1/1", "1", "-1", "01/1", "1/01", "00/1", "-0/1", "-0/5", "--1/1", "1/-1", "1/1/1", "1.5/1", "/1",
        "1/", "-/1", "1/ 1", " 1/1", "1/1 ", "1e3/1", "\u{00bd}", "0x1/1", "", "-",
    ] {
        rejects(&bytes(2, 1, &format!("{}*x0^1", c)));
        rejects(&bytes(4, 1, &format!("{}<=1/1", c)));
    }
}

#[test]
fn malformed_terms_and_polynomials() {
    for body in [
        "1/1*",
        "1/1**x0^1",
        "*x0^1",
        "x0^1",
        "1/1*x0",
        "1/1*x0^",
        "1/1*x0^0",
        "1/1*x0^01",
        "1/1*x0^-1",
        "1/1*x0^+1",
        "1/1*x0^1*x0^2",
        "1/1*x0^1*x1^1*x0^1",
        "1/1*y0^1",
        "1/1*X0^1",
        "1/1*x^1",
        "1/1*x00^1",
        "1/1*x0^1^2",
        "1/1*x0^1x1^1",
        "1/1|",
        "|1/1",
        "1/1||1/1",
        "1/1 |1/1",
        "1/1\t",
        "1/1\n",
        "1/1;1/1", // PI is one polynomial
    ] {
        rejects(&bytes(2, 2, body));
    }
    rejects(b"SKEL1\x02\x011/1\xc3\xa9"); // non-ASCII
}

#[test]
fn malformed_structure() {
    // OT: wrong count, leading zero, empty entry, sign
    rejects(&bytes(5, 2, "0,0,1"));
    rejects(&bytes(5, 2, "0,0,1,1,0"));
    rejects(&bytes(5, 2, "0,0,1,01"));
    rejects(&bytes(5, 2, "0,0,,1"));
    rejects(&bytes(5, 2, "0,0,1,+1"));
    rejects(&bytes(5, 1, ""));
    // PH: arity, separators, empty rows, missing or doubled <=
    rejects(&bytes(4, 2, "1/1<=1/1"));
    rejects(&bytes(4, 2, "1/1,1/1,1/1<=1/1"));
    rejects(&bytes(4, 2, ";"));
    rejects(&bytes(4, 2, "1/1,0/1<=1/1;"));
    rejects(&bytes(4, 2, ";1/1,0/1<=1/1"));
    rejects(&bytes(4, 2, "1/1,0/1"));
    rejects(&bytes(4, 2, "1/1,0/1<=1/1<=2/1"));
    rejects(&bytes(4, 2, "1/1,0/1=<1/1"));
    rejects(&bytes(4, 2, "1/1,0/1<1/1"));
    rejects(&bytes(4, 2, "1/1,0/1<="));
    rejects(&bytes(4, 2, "1/1 ,0/1<=1/1"));
    // IF: bad generator
    rejects(&bytes(3, 2, "1/1*x0^1;1/1*"));
}

#[test]
fn loose_forms_are_accepted() {
    // not in lowest terms, zero coefficients dropped, repeated monomials added, any order
    let a = accepts(&bytes(2, 2, "4/2*x0^1|6/2*x1^1"));
    let b = accepts(&bytes(2, 2, "3/1*x1^1|0/9*x0^5|1/1*x0^1|1/1*x0^1"));
    assert_eq!(a, b);
    assert_eq!(a, bytes(2, 2, "1/1*x0^1|2/3*x1^1"));
    // factors in any order
    assert_eq!(
        accepts(&bytes(2, 2, "1/1*x1^2*x0^1")),
        accepts(&bytes(2, 2, "1/1*x0^1*x1^2"))
    );
    // equations in any order
    assert_eq!(
        accepts(&bytes(1, 2, "E1:-3/1*x1^1|1/1*x0^1*x1^1;E0:2/1*x0^1|-1/1*x0^1*x1^1")),
        bytes(1, 2, "E0:1/1*x0^1|-1/2*x0^1*x1^1;E1:1/2*x0^1*x1^1|-3/2*x1^1")
    );
    // PH: any positive scale and any row order; exact duplicates collapse
    assert_eq!(
        accepts(&bytes(4, 2, "6/3,12/3<=24/3;0/1,-5/1<=0/1;-1/2,0/1<=0/1;-2/1,0/1<=0/1")),
        bytes(4, 2, "-1/1,0/1<=0/1;0/1,-1/1<=0/1;1/1,1/2<=2/1")
    );
    // empty bodies where the grammar allows none: PI, IF, PH
    accepts(&bytes(2, 3, ""));
    accepts(&bytes(3, 3, ""));
    accepts(&bytes(3, 3, ";;"));
    accepts(&bytes(4, 3, ""));
    accepts(&bytes(1, 2, "E0:;E1:"));
    // a polynomial whose terms cancel is zero
    assert_eq!(accepts(&bytes(2, 1, "1/1*x0^1|-2/2*x0^1")), bytes(2, 1, ""));
    // big numbers are fine
    accepts(&bytes(2, 1, "123456789012345678901234567890/987654321098765432109876543210*x0^1"));
}
