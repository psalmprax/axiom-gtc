//! Input bytes (section 6): the header, then a loose body for one of the five kinds.
//!
//! Every rule here comes from sections 3 and 6 of the specification. Where section 6 does not
//! loosen a rule of section 3, the strict rule applies: numbers are written in decimal without
//! leading zeros or a '+', a coefficient always carries `/q`, and '-' appears only before a
//! nonzero numerator. Anything that does not match is an error, never a form.

use std::collections::BTreeMap;

use crate::bigint::BigInt;
use crate::rational::Rational;
use crate::Error;

/// The five magic bytes that start every input and every canonical form.
pub const MAGIC: [u8; 5] = *b"SKEL1";
/// The largest n for which the canonical form is defined (section 2, V9).
pub const MAX_N: usize = 8;
/// Length of the header: magic, kind byte, n byte.
pub const HEADER_LEN: usize = 7;

/// The five kinds of section 5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// kind byte 1: n polynomial equations x_i' = f_i(x)
    VectorField,
    /// kind byte 2: one polynomial
    PolynomialInvariant,
    /// kind byte 3: the linear span of a finite set of polynomials
    InvariantFamily,
    /// kind byte 4: a set of rows a.x <= b
    Polyhedron,
    /// kind byte 5: one binary operation on {0, ..., n-1}
    OperationTable,
}

impl Kind {
    /// The kind byte (typed from the table of section 5).
    pub fn byte(self) -> u8 {
        match self {
            Kind::VectorField => 1,
            Kind::PolynomialInvariant => 2,
            Kind::InvariantFamily => 3,
            Kind::Polyhedron => 4,
            Kind::OperationTable => 5,
        }
    }

    pub fn from_byte(b: u8) -> Option<Kind> {
        match b {
            1 => Some(Kind::VectorField),
            2 => Some(Kind::PolynomialInvariant),
            3 => Some(Kind::InvariantFamily),
            4 => Some(Kind::Polyhedron),
            5 => Some(Kind::OperationTable),
            _ => None,
        }
    }

    /// Short name used in messages.
    pub fn name(self) -> &'static str {
        match self {
            Kind::VectorField => "VF",
            Kind::PolynomialInvariant => "PI",
            Kind::InvariantFamily => "IF",
            Kind::Polyhedron => "PH",
            Kind::OperationTable => "OT",
        }
    }
}

/// An exponent vector: `exps[i]` is the decimal text of the exponent of x_i (no leading zeros,
/// at least 1), or empty when x_i does not occur. Exponents are kept as text because they are
/// only ever written out and compared as bytes; this way no exponent is too large.
pub type Monomial = Vec<Vec<u8>>;

/// A term with a nonzero coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term {
    pub mono: Monomial,
    pub coef: Rational,
}

/// A polynomial: distinct monomials, nonzero coefficients, in no meaningful order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Poly {
    pub terms: Vec<Term>,
}

impl Poly {
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }
}

/// One polyhedron row a.x <= b (some a_j is nonzero).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub a: Vec<Rational>,
    pub b: Rational,
}

/// A parsed body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body {
    /// Equation i of the input at index i.
    VectorField(Vec<Poly>),
    PolynomialInvariant(Poly),
    /// The generators, in input order (the order does not matter).
    InvariantFamily(Vec<Poly>),
    /// The rows, in input order (the order does not matter).
    Polyhedron(Vec<Row>),
    /// T[a][b] at index a*n + b.
    OperationTable(Vec<usize>),
}

/// A parsed input: n and the body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct System {
    pub n: usize,
    pub body: Body,
}

impl System {
    pub fn kind(&self) -> Kind {
        match self.body {
            Body::VectorField(_) => Kind::VectorField,
            Body::PolynomialInvariant(_) => Kind::PolynomialInvariant,
            Body::InvariantFamily(_) => Kind::InvariantFamily,
            Body::Polyhedron(_) => Kind::Polyhedron,
            Body::OperationTable(_) => Kind::OperationTable,
        }
    }
}

/// The header of section 5: `SKEL1`, the kind byte, n as one byte.
pub fn header(kind: Kind, n: usize) -> Vec<u8> {
    let mut h = MAGIC.to_vec();
    h.push(kind.byte());
    h.push(n as u8);
    h
}

fn err<T>(reason: impl Into<String>) -> Result<T, Error> {
    Err(Error::new(reason))
}

/// Non-empty ASCII digits with no leading zero (except "0" itself).
fn is_canonical_decimal(s: &[u8]) -> bool {
    !s.is_empty() && s.iter().all(|c| c.is_ascii_digit()) && (s.len() == 1 || s[0] != b'0')
}

/// A canonical decimal below `bound`.
fn parse_index(s: &[u8], bound: usize, what: &str) -> Result<usize, Error> {
    if !is_canonical_decimal(s) {
        return err(format!("{} {:?} is not a decimal integer without leading zeros", what, lossy(s)));
    }
    if s.len() > 18 {
        return err(format!("{} {} is not below {}", what, lossy(s), bound));
    }
    let v = s.iter().fold(0u64, |acc, &c| acc * 10 + (c - b'0') as u64);
    if v >= bound as u64 {
        return err(format!("{} {} is not below {}", what, v, bound));
    }
    Ok(v as usize)
}

fn lossy(s: &[u8]) -> String {
    let text: String = String::from_utf8_lossy(s).chars().take(40).collect();
    text.replace(['\t', '\n', '\r'], " ")
}

/// A coefficient `p/q`: optional '-' (only before a nonzero p), p and q in decimal without
/// leading zeros, q >= 1. Lowest terms are not required (section 6).
pub fn parse_coefficient(s: &[u8]) -> Result<Rational, Error> {
    let (negative, rest) = match s.first() {
        Some(b'-') => (true, &s[1..]),
        _ => (false, s),
    };
    let slash = match rest.iter().position(|&c| c == b'/') {
        Some(i) => i,
        None => return err(format!("coefficient {:?} has no /q", lossy(s))),
    };
    let (p, q) = (&rest[..slash], &rest[slash + 1..]);
    if !is_canonical_decimal(p) {
        return err(format!("numerator in {:?} is not a decimal integer without leading zeros", lossy(s)));
    }
    if !is_canonical_decimal(q) {
        return err(format!("denominator in {:?} is not a decimal integer without leading zeros", lossy(s)));
    }
    if q == b"0" {
        return err(format!("coefficient {:?} has q = 0", lossy(s)));
    }
    if negative && p == b"0" {
        return err(format!("coefficient {:?} is a negative zero", lossy(s)));
    }
    let mut pv = BigInt::from_decimal_digits(p).expect("checked digits");
    if negative {
        pv = pv.neg();
    }
    let qv = BigInt::from_decimal_digits(q).expect("checked digits");
    Ok(Rational::new(pv, qv).expect("q >= 1"))
}

/// A term: a coefficient optionally followed by `*` and factors `x<i>^<e>` (i < n, e >= 1)
/// joined by `*`, in any order, each variable at most once.
fn parse_term(s: &[u8], n: usize) -> Result<(Monomial, Rational), Error> {
    if s.is_empty() {
        return err("empty term");
    }
    let mut parts = s.split(|&c| c == b'*');
    let coef = parse_coefficient(parts.next().expect("split yields at least one part"))?;
    let mut mono: Monomial = vec![Vec::new(); n];
    for factor in parts {
        if factor.first() != Some(&b'x') {
            return err(format!("factor {:?} is not of the form x<i>^<e>", lossy(factor)));
        }
        let caret = match factor.iter().position(|&c| c == b'^') {
            Some(i) => i,
            None => return err(format!("factor {:?} has no ^<e>", lossy(factor))),
        };
        let i = parse_index(&factor[1..caret], n, "variable index")?;
        let e = &factor[caret + 1..];
        if !is_canonical_decimal(e) || e == b"0" {
            return err(format!(
                "exponent in {:?} is not a decimal integer >= 1 without leading zeros",
                lossy(factor)
            ));
        }
        if !mono[i].is_empty() {
            return err(format!("variable x{} occurs twice in one term", i));
        }
        mono[i] = e.to_vec();
    }
    Ok((mono, coef))
}

/// A polynomial: terms joined by `|`, in any order, possibly none. Repeated monomials are
/// added and zero coefficients dropped (the sums do not depend on the order of the terms).
pub fn parse_poly(s: &[u8], n: usize) -> Result<Poly, Error> {
    let mut acc: BTreeMap<Monomial, Rational> = BTreeMap::new();
    if !s.is_empty() {
        for term in s.split(|&c| c == b'|') {
            let (mono, coef) = parse_term(term, n)?;
            let slot = acc.entry(mono).or_insert_with(Rational::zero);
            *slot = slot.add(&coef);
        }
    }
    let terms = acc
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(mono, coef)| Term { mono, coef })
        .collect();
    Ok(Poly { terms })
}

fn parse_vector_field(body: &[u8], n: usize) -> Result<Vec<Poly>, Error> {
    let parts: Vec<&[u8]> = body.split(|&c| c == b';').collect();
    if parts.len() != n {
        return err(format!("VF needs {} equations joined by ';', found {}", n, parts.len()));
    }
    let mut eqs: Vec<Option<Poly>> = vec![None; n];
    for part in parts {
        if part.first() != Some(&b'E') {
            return err(format!("equation {:?} does not start with E<i>:", lossy(part)));
        }
        let colon = match part.iter().position(|&c| c == b':') {
            Some(i) => i,
            None => return err(format!("equation {:?} has no ':'", lossy(part))),
        };
        let i = parse_index(&part[1..colon], n, "equation index")?;
        if eqs[i].is_some() {
            return err(format!("equation index {} occurs twice", i));
        }
        eqs[i] = Some(parse_poly(&part[colon + 1..], n)?);
    }
    // n parts with distinct indices below n: every index occurs exactly once.
    Ok(eqs.into_iter().map(|e| e.expect("every index present")).collect())
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// A polyhedron row `<c>,...,<c><=<c>` with n coefficients before `<=`.
fn parse_row(s: &[u8], n: usize) -> Result<Row, Error> {
    if s.is_empty() {
        return err("empty polyhedron row");
    }
    let at = match find(s, b"<=") {
        Some(i) => i,
        None => return err(format!("row {:?} has no <=", lossy(s))),
    };
    let (left, right) = (&s[..at], &s[at + 2..]);
    let a: Vec<Rational> = left
        .split(|&c| c == b',')
        .map(parse_coefficient)
        .collect::<Result<_, _>>()?;
    if a.len() != n {
        return err(format!("row {:?} has {} coefficients before <=, expected {}", lossy(s), a.len(), n));
    }
    let b = parse_coefficient(right)?;
    if a.iter().all(|x| x.is_zero()) {
        return err(format!("row {:?} has every a_j = 0", lossy(s)));
    }
    Ok(Row { a, b })
}

fn parse_polyhedron(body: &[u8], n: usize) -> Result<Vec<Row>, Error> {
    if body.is_empty() {
        return Ok(Vec::new()); // zero rows: no constraint at all
    }
    body.split(|&c| c == b';').map(|row| parse_row(row, n)).collect()
}

fn parse_table(body: &[u8], n: usize) -> Result<Vec<usize>, Error> {
    let parts: Vec<&[u8]> = body.split(|&c| c == b',').collect();
    if parts.len() != n * n {
        return err(format!("OT needs {} entries joined by ',', found {}", n * n, parts.len()));
    }
    parts.iter().map(|p| parse_index(p, n, "table entry")).collect()
}

/// Parses input bytes (section 6).
pub fn parse(input: &[u8]) -> Result<System, Error> {
    if input.len() < HEADER_LEN {
        return err(format!("input has {} bytes, shorter than the 7-byte header", input.len()));
    }
    if input[..5] != MAGIC {
        return err("input does not start with SKEL1");
    }
    let kind = match Kind::from_byte(input[5]) {
        Some(k) => k,
        None => return err(format!("kind byte {} is not in 1..5", input[5])),
    };
    let n = input[6] as usize;
    if !(1..=MAX_N).contains(&n) {
        return err(format!("n = {} is not in 1..8", n));
    }
    let body = &input[HEADER_LEN..];
    let body = match kind {
        Kind::VectorField => Body::VectorField(parse_vector_field(body, n)?),
        Kind::PolynomialInvariant => {
            if body.contains(&b';') {
                return err("PI body is one polynomial and may not contain ';'");
            }
            Body::PolynomialInvariant(parse_poly(body, n)?)
        }
        Kind::InvariantFamily => Body::InvariantFamily(
            body.split(|&c| c == b';')
                .map(|p| parse_poly(p, n))
                .collect::<Result<_, _>>()?,
        ),
        Kind::Polyhedron => Body::Polyhedron(parse_polyhedron(body, n)?),
        Kind::OperationTable => Body::OperationTable(parse_table(body, n)?),
    };
    Ok(System { n, body })
}
