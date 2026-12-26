//! Test-side helpers, private to this implementation's development:
//!
//! - a seeded generator (SplitMix64) of random systems of all five kinds, written out in the
//!   loose grammar of section 6 (terms, factors, equations, generators and rows in random
//!   order, coefficients not in lowest terms, zero terms, repeated monomials, row scales);
//! - renaming by a permutation at the level of the input *text* (independent of the engine);
//! - a slow, straightforward normalizer for the identity permutation (independent of the
//!   engine's caches), used by the oracles of section 9.
#![allow(dead_code)]

use std::collections::{HashSet, VecDeque};

use skeleton_canon::bigint::BigInt;
use skeleton_canon::parse::{self, Body, Monomial, Poly};
use skeleton_canon::Rational;

// ---------------------------------------------------------------------------------------------
// Seeded generator.
// ---------------------------------------------------------------------------------------------

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform in lo..=hi.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }

    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next_u64() % den < num
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }

    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        self.shuffle(&mut p);
        p
    }

    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }

    /// A decimal string of `len` digits without a leading zero.
    pub fn digits(&mut self, len: usize) -> String {
        let mut s = String::new();
        s.push((b'1' + self.below(9) as u8) as char);
        for _ in 1..len {
            s.push((b'0' + self.below(10) as u8) as char);
        }
        s
    }
}

pub fn q(n: i64, d: i64) -> Rational {
    Rational::from_i64s(n, d).unwrap()
}

pub fn header(kind: u8, n: usize) -> Vec<u8> {
    let mut h = b"SKEL1".to_vec();
    h.push(kind);
    h.push(n as u8);
    h
}

pub fn make_input(kind: u8, n: usize, body: &str) -> Vec<u8> {
    let mut v = header(kind, n);
    v.extend_from_slice(body.as_bytes());
    v
}

/// A printable description of an input, for failure messages.
pub fn show(input: &[u8]) -> String {
    format!(
        "kind {} n {} body {:?}",
        input[5],
        input[6],
        String::from_utf8_lossy(&input[7..])
    )
}

/// A random nonzero coefficient: mostly small, sometimes +-1, sometimes medium, sometimes huge.
pub fn rand_coef(rng: &mut Rng) -> Rational {
    match rng.below(20) {
        0..=11 => {
            let mut n = rng.int(-6, 6);
            if n == 0 {
                n = 1;
            }
            q(n, rng.int(1, 4))
        }
        12..=14 => q(if rng.chance(1, 2) { 1 } else { -1 }, 1),
        15..=17 => {
            let mut n = rng.int(-1_000_000, 1_000_000);
            if n == 0 {
                n = 7;
            }
            q(n, rng.int(1, 10_000))
        }
        _ => {
            let len = 20 + rng.below(25);
            let num = BigInt::parse_decimal(&rng.digits(len)).unwrap();
            let num = if rng.chance(1, 2) { num.neg() } else { num };
            let dlen = 1 + rng.below(25);
            let den = BigInt::parse_decimal(&rng.digits(dlen)).unwrap();
            Rational::new(num, den).unwrap()
        }
    }
}

/// A small coefficient (for polyhedra, where coincidences matter), zero allowed or not.
pub fn small_coef(rng: &mut Rng, allow_zero: bool) -> Rational {
    if rng.chance(1, 10) {
        return rand_coef(rng);
    }
    let mut n = rng.int(-3, 3);
    if n == 0 && !allow_zero {
        n = if rng.chance(1, 2) { 1 } else { -1 };
    }
    q(n, rng.int(1, 2))
}

/// A random exponent vector: 0 to 3 variables, exponents mostly 1 or 2, sometimes multi-digit
/// (so that byte order and numeric order disagree, e.g. x0^10 < x0^2).
pub fn rand_exps(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut exps = vec![0u32; n];
    let vars = match rng.below(8) {
        0 => 0,
        1..=3 => 1,
        4..=6 => 2,
        _ => 3,
    }
    .min(n);
    let idx = rng.permutation(n);
    for &i in idx.iter().take(vars) {
        exps[i] = match rng.below(20) {
            0..=11 => 1,
            12..=16 => 2,
            17 => 3,
            _ => rng.pick(&[10, 11, 12, 20, 100]),
        };
    }
    exps
}

fn ex(n: usize, pairs: &[(usize, u32)]) -> Vec<u32> {
    let mut v = vec![0u32; n];
    for &(i, e) in pairs {
        v[i] = e;
    }
    v
}

// ---------------------------------------------------------------------------------------------
// Abstract test systems.
// ---------------------------------------------------------------------------------------------

/// Terms (coefficient, exponents); may hold zero coefficients and repeated monomials.
pub type TPoly = Vec<(Rational, Vec<u32>)>;

#[derive(Clone, Debug)]
pub enum TSys {
    Vf(Vec<TPoly>),
    Pi(TPoly),
    If(Vec<TPoly>),
    Ph(Vec<(Vec<Rational>, Rational)>),
    Ot(Vec<usize>),
}

#[derive(Clone, Debug)]
pub struct TCase {
    pub n: usize,
    pub sys: TSys,
}

impl TCase {
    pub fn kind(&self) -> u8 {
        match self.sys {
            TSys::Vf(_) => 1,
            TSys::Pi(_) => 2,
            TSys::If(_) => 3,
            TSys::Ph(_) => 4,
            TSys::Ot(_) => 5,
        }
    }
}

pub fn rand_poly(rng: &mut Rng, n: usize, max_terms: usize) -> TPoly {
    let count = rng.below(max_terms + 1);
    (0..count).map(|_| (rand_coef(rng), rand_exps(rng, n))).collect()
}

pub fn rand_row(rng: &mut Rng, n: usize) -> (Vec<Rational>, Rational) {
    loop {
        let a: Vec<Rational> = (0..n)
            .map(|_| {
                let allow_zero = rng.chance(1, 3);
                small_coef(rng, allow_zero)
            })
            .collect();
        if a.iter().any(|x| !x.is_zero()) {
            let b = small_coef(rng, true);
            return (a, b);
        }
    }
}

/// Class A: random systems.
pub fn rand_case(rng: &mut Rng, kind: u8, n: usize) -> TCase {
    let sys = match kind {
        1 => {
            let per_eq = if n <= 4 { 3 } else { 2 };
            TSys::Vf((0..n).map(|_| rand_poly(rng, n, per_eq)).collect())
        }
        2 => TSys::Pi(rand_poly(rng, n, 5)),
        3 => {
            let g = 1 + rng.below(3);
            let mut gens: Vec<TPoly> = (0..g).map(|_| rand_poly(rng, n, 4)).collect();
            if rng.chance(1, 4) {
                // a generator that is a combination of the others (rank deficiency)
                let mut combo = TPoly::new();
                for p in gens.clone() {
                    let c = rand_coef(rng);
                    combo.extend(p.into_iter().map(|(x, e)| (x.mul(&c), e)));
                }
                gens.push(combo);
            }
            if rng.chance(1, 10) {
                gens.push(TPoly::new());
            }
            TSys::If(gens)
        }
        4 => {
            let rows = rng.below(n + 3);
            TSys::Ph((0..rows).map(|_| rand_row(rng, n)).collect())
        }
        5 => {
            if rng.chance(1, 3) {
                return symmetric_case(rng, 5, n);
            }
            TSys::Ot((0..n * n).map(|_| rng.below(n)).collect())
        }
        _ => panic!("kind"),
    };
    TCase { n, sys }
}

/// Class B: maximum symmetry (equal coefficients, all-equal terms, symmetric tables and
/// polytopes).
pub fn symmetric_case(rng: &mut Rng, kind: u8, n: usize) -> TCase {
    let c = if rng.chance(1, 2) { q(1, 1) } else { rand_coef(rng) };
    let variant = rng.below(5);
    let sys = match kind {
        1 => TSys::Vf(
            (0..n)
                .map(|i| match variant {
                    0 => vec![(c.clone(), ex(n, &[((i + 1) % n, 1)])), (c.neg(), ex(n, &[(i, 1)]))],
                    1 => vec![(c.clone(), ex(n, &[]))],
                    2 => vec![(c.clone(), ex(n, &[(i, 2)]))],
                    3 => (0..n).map(|j| (c.clone(), ex(n, &[(j, 1)]))).collect(),
                    _ => vec![(c.clone(), ex(n, &[(i, 1), ((i + 1) % n, 1)]))],
                })
                .collect(),
        ),
        2 => TSys::Pi(match variant {
            0 => (0..n).map(|i| (c.clone(), ex(n, &[(i, 1)]))).collect(),
            1 => (0..n).map(|i| (c.clone(), ex(n, &[(i, 2)]))).collect(),
            2 => vec![(c.clone(), vec![1; n])],
            3 => {
                let mut p = TPoly::new();
                for i in 0..n {
                    for j in i + 1..n {
                        p.push((c.clone(), ex(n, &[(i, 1), (j, 1)])));
                    }
                }
                p
            }
            _ => {
                let mut p: TPoly = (0..n).map(|i| (q(1, 1), ex(n, &[(i, 3)]))).collect();
                p.push((c.clone(), ex(n, &[])));
                p
            }
        }),
        3 => TSys::If(match variant {
            0 => (0..n).map(|i| vec![(c.clone(), ex(n, &[(i, 1)]))]).collect(),
            1 if n >= 2 => (0..n - 1)
                .map(|i| vec![(q(1, 1), ex(n, &[(i, 1)])), (q(-1, 1), ex(n, &[(i + 1, 1)]))])
                .collect(),
            2 => {
                let mut g: Vec<TPoly> = (0..n).map(|i| vec![(c.clone(), ex(n, &[(i, 2)]))]).collect();
                g.push(vec![(q(1, 1), ex(n, &[]))]);
                g
            }
            3 => vec![(0..n).map(|i| (c.clone(), ex(n, &[(i, 1)]))).collect(), vec![(c.clone(), ex(n, &[]))]],
            _ => {
                let mut g: Vec<TPoly> = Vec::new();
                for i in 0..n {
                    for j in i + 1..n {
                        g.push(vec![(q(1, 1), ex(n, &[(i, 1), (j, 1)]))]);
                    }
                }
                if g.is_empty() {
                    g.push(TPoly::new());
                }
                g
            }
        }),
        4 => TSys::Ph(match variant {
            0 => {
                let mut rows = Vec::new();
                for i in 0..n {
                    let mut lo = vec![Rational::zero(); n];
                    lo[i] = q(-1, 1);
                    rows.push((lo, Rational::zero()));
                    let mut hi = vec![Rational::zero(); n];
                    hi[i] = q(1, 1);
                    rows.push((hi, q(1, 1)));
                }
                rows
            }
            1 => {
                let mut rows = Vec::new();
                for i in 0..n {
                    let mut lo = vec![Rational::zero(); n];
                    lo[i] = q(-1, 1);
                    rows.push((lo, Rational::zero()));
                }
                rows.push((vec![q(1, 1); n], q(1, 1)));
                rows
            }
            2 if n <= 3 => {
                let mut rows = Vec::new();
                for mask in 0..(1usize << n) {
                    let a = (0..n).map(|i| if mask >> i & 1 == 1 { q(-1, 1) } else { q(1, 1) }).collect();
                    rows.push((a, q(1, 1)));
                }
                rows
            }
            3 => Vec::new(),
            _ => {
                let mut rows = Vec::new();
                for i in 0..n {
                    let mut hi = vec![Rational::zero(); n];
                    hi[i] = q(2, 1);
                    rows.push((hi.clone(), q(4, 1)));
                    rows.push((hi, q(4, 1))); // an exact duplicate
                }
                rows
            }
        }),
        5 => {
            let k = rng.below(n);
            let mut t = Vec::with_capacity(n * n);
            for a in 0..n {
                for b in 0..n {
                    t.push(match variant {
                        0 => a,           // left-zero semigroup
                        1 => b,           // right-zero semigroup
                        2 => (a + b) % n, // cyclic group
                        3 => k,           // constant
                        _ => a.max(b),    // max semilattice
                    });
                }
            }
            TSys::Ot(t)
        }
        _ => panic!("kind"),
    };
    TCase { n, sys }
}

/// Class C: degenerate systems (all zero, a single nonzero term, negative leading
/// coefficients, empty constraint sets).
pub fn degenerate_case(rng: &mut Rng, kind: u8, n: usize) -> TCase {
    let variant = rng.below(4);
    let neg = rand_coef(rng).abs().neg();
    let sys = match kind {
        1 => {
            let mut eqs: Vec<TPoly> = vec![TPoly::new(); n];
            match variant {
                0 => {}
                1 => {
                    let i = rng.below(n);
                    eqs[i].push((rand_coef(rng), rand_exps(rng, n)));
                }
                2 => {
                    for (i, eq) in eqs.iter_mut().enumerate() {
                        eq.push((neg.clone(), ex(n, &[(i, 1)])));
                    }
                }
                _ => {
                    let i = rng.below(n);
                    eqs[i].push((neg.clone(), ex(n, &[])));
                    eqs[i].push((rand_coef(rng), rand_exps(rng, n)));
                }
            }
            TSys::Vf(eqs)
        }
        2 => TSys::Pi(match variant {
            0 => TPoly::new(),
            1 => vec![(rand_coef(rng), rand_exps(rng, n))],
            2 => vec![(neg.clone(), ex(n, &[])), (q(1, 1), rand_exps(rng, n))],
            _ => vec![(q(3, 1), ex(n, &[(0, 1)])), (q(-3, 1), ex(n, &[(0, 1)]))], // cancels to zero
        }),
        3 => TSys::If(match variant {
            0 => vec![TPoly::new()],
            1 => vec![TPoly::new(), TPoly::new(), TPoly::new()],
            2 => vec![vec![(rand_coef(rng), rand_exps(rng, n))]],
            _ => {
                let p = rand_poly(rng, n, 3);
                vec![p.clone(), p]
            }
        }),
        4 => TSys::Ph(match variant {
            0 => Vec::new(),
            1 => vec![rand_row(rng, n)],
            2 => vec![((0..n).map(|_| neg.clone()).collect(), neg.clone())],
            _ => vec![rand_row(rng, n), rand_row(rng, n)],
        }),
        5 => TSys::Ot(match variant {
            0 => vec![0; n * n],
            1 => (0..n * n).map(|i| i / n).collect(),
            2 => (0..n * n).map(|i| i % n).collect(),
            _ => vec![n - 1; n * n],
        }),
        _ => panic!("kind"),
    };
    TCase { n, sys }
}

/// A case from class A, B or C.
pub fn any_case(rng: &mut Rng, kind: u8, n: usize) -> TCase {
    match rng.below(10) {
        0..=5 => rand_case(rng, kind, n),
        6..=7 => symmetric_case(rng, kind, n),
        _ => degenerate_case(rng, kind, n),
    }
}

// ---------------------------------------------------------------------------------------------
// Writing inputs in the loose grammar.
// ---------------------------------------------------------------------------------------------

/// A coefficient written p*k/q*k for a random k >= 1 (not in lowest terms when k > 1).
pub fn loose_coef_text(c: &Rational, rng: &mut Rng) -> String {
    let k = BigInt::from_i64(rng.pick(&[1, 1, 1, 1, 2, 3, 5, 12]));
    format!("{}/{}", c.numer().mul(&k), c.denom().mul(&k))
}

fn term_text(c: &Rational, exps: &[u32], rng: &mut Rng) -> String {
    let mut s = loose_coef_text(c, rng);
    let mut vars: Vec<usize> = (0..exps.len()).filter(|&i| exps[i] > 0).collect();
    rng.shuffle(&mut vars);
    for i in vars {
        s.push_str(&format!("*x{}^{}", i, exps[i]));
    }
    s
}

fn poly_text_loose(p: &TPoly, n: usize, rng: &mut Rng) -> String {
    let mut terms: TPoly = Vec::new();
    for (c, e) in p {
        if rng.chance(1, 6) {
            // the same monomial twice, adding up to c
            let c1 = rand_coef(rng);
            terms.push((c1.clone(), e.clone()));
            terms.push((c.sub(&c1), e.clone()));
        } else {
            terms.push((c.clone(), e.clone()));
        }
    }
    if rng.chance(1, 10) {
        terms.push((Rational::zero(), rand_exps(rng, n)));
    }
    rng.shuffle(&mut terms);
    let parts: Vec<String> = terms.iter().map(|(c, e)| term_text(c, e, rng)).collect();
    parts.join("|")
}

/// The input bytes of a case, with every free choice of the loose grammar randomized.
pub fn serialize(case: &TCase, rng: &mut Rng) -> Vec<u8> {
    let n = case.n;
    let body = match &case.sys {
        TSys::Vf(eqs) => {
            let mut parts: Vec<String> =
                eqs.iter().enumerate().map(|(i, p)| format!("E{}:{}", i, poly_text_loose(p, n, rng))).collect();
            rng.shuffle(&mut parts);
            parts.join(";")
        }
        TSys::Pi(p) => poly_text_loose(p, n, rng),
        TSys::If(gens) => {
            let mut parts: Vec<String> = gens.iter().map(|g| poly_text_loose(g, n, rng)).collect();
            rng.shuffle(&mut parts);
            parts.join(";")
        }
        TSys::Ph(rows) => {
            let mut parts: Vec<String> = rows
                .iter()
                .map(|(a, b)| {
                    let (sn, sd) = (rng.int(1, 6), rng.int(1, 6));
                    let s = q(sn, sd); // a positive row scale
                    let a: Vec<String> = a.iter().map(|x| loose_coef_text(&x.mul(&s), rng)).collect();
                    format!("{}<={}", a.join(","), loose_coef_text(&b.mul(&s), rng))
                })
                .collect();
            rng.shuffle(&mut parts);
            parts.join(";")
        }
        TSys::Ot(t) => t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
    };
    make_input(case.kind(), n, &body)
}

/// The case renamed by sigma (variable i becomes sigma(i); VF equation i becomes sigma(i); OT
/// relabelled as T'[sigma a][sigma b] = sigma(T[a][b])).
pub fn relabel(case: &TCase, sigma: &[usize]) -> TCase {
    let n = case.n;
    let rp = |p: &TPoly| -> TPoly {
        p.iter()
            .map(|(c, e)| {
                let mut ne = vec![0u32; n];
                for i in 0..n {
                    ne[sigma[i]] = e[i];
                }
                (c.clone(), ne)
            })
            .collect()
    };
    let sys = match &case.sys {
        TSys::Vf(eqs) => {
            let mut ne: Vec<TPoly> = vec![TPoly::new(); n];
            for (i, p) in eqs.iter().enumerate() {
                ne[sigma[i]] = rp(p);
            }
            TSys::Vf(ne)
        }
        TSys::Pi(p) => TSys::Pi(rp(p)),
        TSys::If(g) => TSys::If(g.iter().map(&rp).collect()),
        TSys::Ph(rows) => TSys::Ph(
            rows.iter()
                .map(|(a, b)| {
                    let mut na = vec![Rational::zero(); n];
                    for j in 0..n {
                        na[sigma[j]] = a[j].clone();
                    }
                    (na, b.clone())
                })
                .collect(),
        ),
        TSys::Ot(t) => {
            let mut nt = vec![0usize; n * n];
            for a in 0..n {
                for b in 0..n {
                    nt[sigma[a] * n + sigma[b]] = sigma[t[a * n + b]];
                }
            }
            TSys::Ot(nt)
        }
    };
    TCase { n, sys }
}

/// The case under the kind's scale group: one nonzero scale (VF, PI), a nonzero scale per
/// generator plus a change of basis (IF: the span is unchanged), a positive scale per row (PH).
pub fn rescale(case: &TCase, rng: &mut Rng) -> TCase {
    fn scaled(p: &TPoly, c: &Rational) -> TPoly {
        p.iter().map(|(x, e)| (x.mul(c), e.clone())).collect()
    }
    let sys = match &case.sys {
        TSys::Vf(eqs) => {
            let c = rand_coef(rng);
            TSys::Vf(eqs.iter().map(|p| scaled(p, &c)).collect())
        }
        TSys::Pi(p) => {
            let c = rand_coef(rng);
            TSys::Pi(scaled(p, &c))
        }
        TSys::If(gens) => {
            let mut g: Vec<TPoly> = gens.iter().map(|p| scaled(p, &rand_coef(rng))).collect();
            if g.len() >= 2 && rng.chance(1, 2) {
                let extra = scaled(&g[1], &rand_coef(rng));
                g[0].extend(extra);
            }
            TSys::If(g)
        }
        TSys::Ph(rows) => TSys::Ph(
            rows.iter()
                .map(|(a, b)| {
                    let (sn, sd) = (rng.int(1, 9), rng.int(1, 9));
                    let s = q(sn, sd);
                    (a.iter().map(|x| x.mul(&s)).collect(), b.mul(&s))
                })
                .collect(),
        ),
        TSys::Ot(t) => TSys::Ot(t.clone()),
    };
    TCase { n: case.n, sys }
}

// ---------------------------------------------------------------------------------------------
// Renaming input text.
// ---------------------------------------------------------------------------------------------

pub fn transposition(n: usize, k: usize) -> Vec<usize> {
    let mut s: Vec<usize> = (0..n).collect();
    s.swap(k, k + 1);
    s
}

/// Applies sigma to an input at the level of its text: `x<i>` becomes `x<sigma(i)>` (and VF's
/// `E<i>` becomes `E<sigma(i)>`); a PH row's entry j moves to column sigma(j); an OT becomes
/// T'[sigma a][sigma b] = sigma(T[a][b]). The result is again valid loose input.
pub fn apply_sigma_text(input: &[u8], sigma: &[usize]) -> Vec<u8> {
    let (kind, n) = (input[5], input[6] as usize);
    let body = &input[7..];
    let mut out = input[..7].to_vec();
    match kind {
        1..=3 => {
            let mut i = 0;
            while i < body.len() {
                let c = body[i];
                out.push(c);
                i += 1;
                if c == b'x' || (kind == 1 && c == b'E') {
                    let start = i;
                    while i < body.len() && body[i].is_ascii_digit() {
                        i += 1;
                    }
                    let idx: usize = std::str::from_utf8(&body[start..i]).unwrap().parse().unwrap();
                    out.extend_from_slice(sigma[idx].to_string().as_bytes());
                }
            }
        }
        4 => {
            if !body.is_empty() {
                let text = std::str::from_utf8(body).unwrap();
                let rows: Vec<String> = text
                    .split(';')
                    .map(|row| {
                        let (left, right) = row.split_once("<=").unwrap();
                        let mut na = vec![""; n];
                        for (j, x) in left.split(',').enumerate() {
                            na[sigma[j]] = x;
                        }
                        format!("{}<={}", na.join(","), right)
                    })
                    .collect();
                out.extend_from_slice(rows.join(";").as_bytes());
            }
        }
        5 => {
            let t: Vec<usize> =
                std::str::from_utf8(body).unwrap().split(',').map(|s| s.parse().unwrap()).collect();
            let mut nt = vec![0usize; n * n];
            for a in 0..n {
                for b in 0..n {
                    nt[sigma[a] * n + sigma[b]] = sigma[t[a * n + b]];
                }
            }
            let text: Vec<String> = nt.iter().map(|v| v.to_string()).collect();
            out.extend_from_slice(text.join(",").as_bytes());
        }
        _ => panic!("unknown kind {}", kind),
    }
    out
}

// ---------------------------------------------------------------------------------------------
// A slow, direct normalizer for the identity permutation.
// ---------------------------------------------------------------------------------------------

fn key_text(m: &Monomial) -> String {
    let parts: Vec<String> = m
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.is_empty())
        .map(|(i, e)| format!("x{}^{}", i, std::str::from_utf8(e).unwrap()))
        .collect();
    parts.join("*")
}

fn sorted_terms(p: &Poly) -> Vec<(String, Rational)> {
    let mut v: Vec<(String, Rational)> = p.terms.iter().map(|t| (key_text(&t.mono), t.coef.clone())).collect();
    v.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    v
}

fn poly_text(terms: &[(String, Rational)], lambda: &Rational) -> String {
    let parts: Vec<String> = terms
        .iter()
        .map(|(k, c)| {
            let x = c.div(lambda).unwrap();
            if k.is_empty() {
                x.to_string()
            } else {
                format!("{}*{}", x, k)
            }
        })
        .collect();
    parts.join("|")
}

fn naive_rref_body(gens: &[Poly]) -> String {
    let mut keys: Vec<String> = gens.iter().flat_map(|g| g.terms.iter().map(|t| key_text(&t.mono))).collect();
    keys.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    keys.dedup();
    let m = keys.len();
    let mut mat: Vec<Vec<Rational>> = gens
        .iter()
        .map(|g| {
            let mut row = vec![Rational::zero(); m];
            for t in &g.terms {
                let k = key_text(&t.mono);
                let c = keys.iter().position(|x| *x == k).unwrap();
                row[c] = t.coef.clone();
            }
            row
        })
        .collect();
    let mut r = 0;
    for c in 0..m {
        if r == mat.len() {
            break;
        }
        let Some(p) = (r..mat.len()).find(|&i| !mat[i][c].is_zero()) else {
            continue;
        };
        mat.swap(r, p);
        let piv = mat[r][c].clone();
        mat[r] = mat[r].iter().map(|x| x.div(&piv).unwrap()).collect();
        let prow = mat[r].clone();
        for (i, row) in mat.iter_mut().enumerate() {
            if i != r && !row[c].is_zero() {
                let f = row[c].clone();
                *row = row.iter().zip(&prow).map(|(x, y)| x.sub(&f.mul(y))).collect();
            }
        }
        r += 1;
    }
    mat.truncate(r);
    let rows: Vec<String> = mat
        .iter()
        .map(|row| {
            let terms: Vec<(String, Rational)> =
                (0..m).filter(|&c| !row[c].is_zero()).map(|c| (keys[c].clone(), row[c].clone())).collect();
            poly_text(&terms, &Rational::one())
        })
        .collect();
    rows.join(";")
}

/// The body of an input under the identity permutation, computed directly from section 5, and
/// the divisor used (VF, PI; 1/1 otherwise).
pub fn naive_body(input: &[u8]) -> (Vec<u8>, Rational) {
    let sys = parse::parse(input).unwrap_or_else(|e| panic!("generated input refused ({}): {}", e, show(input)));
    match &sys.body {
        Body::VectorField(eqs) => {
            let polys: Vec<Vec<(String, Rational)>> = eqs.iter().map(sorted_terms).collect();
            let lambda = polys.iter().find(|p| !p.is_empty()).map(|p| p[0].1.clone()).unwrap_or_else(Rational::one);
            let parts: Vec<String> =
                polys.iter().enumerate().map(|(i, p)| format!("E{}:{}", i, poly_text(p, &lambda))).collect();
            (parts.join(";").into_bytes(), lambda)
        }
        Body::PolynomialInvariant(p) => {
            let ts = sorted_terms(p);
            let lambda = ts.first().map(|t| t.1.clone()).unwrap_or_else(Rational::one);
            (poly_text(&ts, &lambda).into_bytes(), lambda)
        }
        Body::InvariantFamily(gens) => (naive_rref_body(gens).into_bytes(), Rational::one()),
        Body::Polyhedron(rows) => {
            let mut strs: Vec<String> = rows
                .iter()
                .map(|row| {
                    let j = row.a.iter().position(|x| !x.is_zero()).unwrap();
                    let d = row.a[j].abs();
                    let a: Vec<String> = row.a.iter().map(|x| x.div(&d).unwrap().to_string()).collect();
                    format!("{}<={}", a.join(","), row.b.div(&d).unwrap())
                })
                .collect();
            strs.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            strs.dedup();
            (strs.join(";").into_bytes(), Rational::one())
        }
        Body::OperationTable(t) => {
            let text: Vec<String> = t.iter().map(|v| v.to_string()).collect();
            (text.join(",").into_bytes(), Rational::one())
        }
    }
}

/// For VF and PI: rename the input by sigma, divide every coefficient by the given lambda and
/// write the polynomial strings, with no further normalization (the reachability oracle).
pub fn apply_sigma_and_lambda(input: &[u8], sigma: &[usize], lambda: &Rational) -> Vec<u8> {
    let renamed = apply_sigma_text(input, sigma);
    let sys = parse::parse(&renamed).unwrap();
    match &sys.body {
        Body::VectorField(eqs) => {
            let parts: Vec<String> = eqs
                .iter()
                .enumerate()
                .map(|(i, p)| format!("E{}:{}", i, poly_text(&sorted_terms(p), lambda)))
                .collect();
            parts.join(";").into_bytes()
        }
        Body::PolynomialInvariant(p) => poly_text(&sorted_terms(p), lambda).into_bytes(),
        _ => panic!("only VF and PI divide by a lambda"),
    }
}

/// Section 9's first oracle: the orbit generated by repeatedly applying the adjacent
/// transpositions to the input text until no new body appears (no loop over S_n). Returns the
/// set of bodies reached.
pub fn bfs_orbit(input: &[u8]) -> HashSet<Vec<u8>> {
    let n = input[6] as usize;
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    seen.insert(naive_body(input).0);
    queue.push_back(input.to_vec());
    while let Some(text) = queue.pop_front() {
        for k in 0..n.saturating_sub(1) {
            let next = apply_sigma_text(&text, &transposition(n, k));
            if seen.insert(naive_body(&next).0) {
                queue.push_back(next);
            }
        }
    }
    seen
}

/// All permutations of 0..n in lexicographic order, built by recursion (independent of the
/// engine's next-permutation step).
pub fn all_permutations(n: usize) -> Vec<Vec<usize>> {
    fn rec(prefix: &mut Vec<usize>, used: &mut Vec<bool>, n: usize, out: &mut Vec<Vec<usize>>) {
        if prefix.len() == n {
            out.push(prefix.clone());
            return;
        }
        for v in 0..n {
            if !used[v] {
                used[v] = true;
                prefix.push(v);
                rec(prefix, used, n, out);
                prefix.pop();
                used[v] = false;
            }
        }
    }
    let mut out = Vec::new();
    rec(&mut Vec::new(), &mut vec![false; n], n, &mut out);
    out
}
