//! The canonical form of section 5: the body of a system under a permutation sigma, and the
//! smallest body over all sigma in S_n.
//!
//! Under sigma, variable i is renamed sigma(i): a monomial alpha becomes beta with
//! beta[sigma(i)] = alpha[i], so the exponent of new variable j is alpha[inv[j]] where
//! inv = sigma^-1. Every builder writes the body for one sigma into a reused buffer; the
//! rational arithmetic is done once up front (or once per cache key), so the loop over the n!
//! permutations only renames, sorts and copies bytes.

use std::collections::{HashMap, HashSet};

use crate::parse::{Body, Monomial, Poly, Row, System};
use crate::rational::Rational;

/// Token for "nothing was divided" (lambda = 1/1).
const NO_LAMBDA: usize = usize::MAX;

/// The result of the loop over S_n.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The smallest body (without the header).
    pub body: Vec<u8>,
    /// The number of distinct bodies over S_n.
    pub orbit_size: u64,
    /// The lexicographically smallest sigma giving the smallest body; sigma[i] is the canonical
    /// index of input variable i.
    pub sigma: Vec<usize>,
    /// The divisor used at that sigma (VF and PI), else 1/1.
    pub lambda: Rational,
}

trait BodyBuilder {
    /// Appends the body under sigma (inv = sigma^-1) to `out` and returns a lambda token.
    fn build(&mut self, sigma: &[usize], inv: &[usize], out: &mut Vec<u8>) -> usize;
    /// The rational divisor a token stands for.
    fn lambda(&self, token: usize) -> Rational;
}

fn builder_for(sys: &System) -> Box<dyn BodyBuilder> {
    let n = sys.n;
    match &sys.body {
        Body::VectorField(eqs) => Box::new(PolyBuilder::new(eqs, true)),
        Body::PolynomialInvariant(p) => Box::new(PolyBuilder::new(std::slice::from_ref(p), false)),
        Body::InvariantFamily(gens) => Box::new(SpanBuilder::new(gens)),
        Body::Polyhedron(rows) => Box::new(PolyhedronBuilder::new(n, rows)),
        Body::OperationTable(table) => Box::new(TableBuilder { n, table: table.clone() }),
    }
}

/// Steps `p` to the next permutation in lexicographic order; false after the last one.
pub fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// Loops over all of S_n in lexicographic order of (sigma(0), ..., sigma(n-1)), keeping the
/// first sigma that reaches the smallest body and counting the distinct bodies.
pub fn canonical_outcome(sys: &System) -> Outcome {
    let n = sys.n;
    let mut builder = builder_for(sys);
    let mut sigma: Vec<usize> = (0..n).collect();
    let mut inv = vec![0usize; n];
    let mut buf: Vec<u8> = Vec::new();
    let mut best: Vec<u8> = Vec::new();
    let mut best_sigma: Vec<usize> = sigma.clone();
    let mut best_token = NO_LAMBDA;
    let mut first = true;
    let mut bodies: HashSet<Vec<u8>> = HashSet::new();
    loop {
        for (i, &s) in sigma.iter().enumerate() {
            inv[s] = i;
        }
        buf.clear();
        let token = builder.build(&sigma, &inv, &mut buf);
        if first || buf < best {
            best.clear();
            best.extend_from_slice(&buf);
            best_sigma.copy_from_slice(&sigma);
            best_token = token;
            first = false;
        }
        if !bodies.contains(buf.as_slice()) {
            bodies.insert(buf.clone());
        }
        if !next_permutation(&mut sigma) {
            break;
        }
    }
    Outcome {
        body: best,
        orbit_size: bodies.len() as u64,
        sigma: best_sigma,
        lambda: builder.lambda(best_token),
    }
}

/// The body under one sigma (a permutation of 0..n) and the divisor used there.
pub fn body_at(sys: &System, sigma: &[usize]) -> (Vec<u8>, Rational) {
    let mut builder = builder_for(sys);
    let mut inv = vec![0usize; sys.n];
    for (i, &s) in sigma.iter().enumerate() {
        inv[s] = i;
    }
    let mut out = Vec::new();
    let token = builder.build(sigma, &inv, &mut out);
    (out, builder.lambda(token))
}

/// Appends v in decimal.
fn push_decimal(out: &mut Vec<u8>, mut v: usize) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend_from_slice(&tmp[i..]);
}

/// Appends the factor string (section 4) of a renamed monomial: for each new variable j in
/// increasing order with a positive exponent, `x<j>^<e>`, joined by `*`. The exponent of new
/// variable j is the input exponent of variable inv[j].
fn push_key(out: &mut Vec<u8>, exps: &[Vec<u8>], inv: &[usize]) {
    let mut first = true;
    for (j, &i) in inv.iter().enumerate() {
        let e = &exps[i];
        if e.is_empty() {
            continue;
        }
        if !first {
            out.push(b'*');
        }
        first = false;
        out.push(b'x');
        push_decimal(out, j);
        out.push(b'^');
        out.extend_from_slice(e);
    }
}

// ---------------------------------------------------------------------------------------------
// VF and PI: rename, divide by lambda, write polynomial strings.
// ---------------------------------------------------------------------------------------------

struct PolyBuilder {
    vf: bool,
    term_exps: Vec<Monomial>,
    term_class: Vec<usize>,
    /// The distinct coefficient values; a lambda is always one of them.
    classes: Vec<Rational>,
    /// Term ids of each input equation (one list for PI).
    eq_terms: Vec<Vec<usize>>,
    /// quotients[l][c] = text of classes[c] / classes[l], filled on first use of lambda l.
    quotients: Vec<Option<Vec<Vec<u8>>>>,
    keys: Vec<u8>,
    key_range: Vec<(usize, usize)>,
    sorted: Vec<Vec<usize>>,
}

impl PolyBuilder {
    fn new(polys: &[Poly], vf: bool) -> PolyBuilder {
        let mut term_exps = Vec::new();
        let mut term_class = Vec::new();
        let mut classes: Vec<Rational> = Vec::new();
        let mut class_of: HashMap<Rational, usize> = HashMap::new();
        let mut eq_terms = Vec::with_capacity(polys.len());
        for p in polys {
            let mut list = Vec::with_capacity(p.terms.len());
            for t in &p.terms {
                list.push(term_exps.len());
                term_exps.push(t.mono.clone());
                let c = *class_of.entry(t.coef.clone()).or_insert_with(|| {
                    classes.push(t.coef.clone());
                    classes.len() - 1
                });
                term_class.push(c);
            }
            eq_terms.push(list);
        }
        let terms = term_exps.len();
        PolyBuilder {
            vf,
            term_exps,
            term_class,
            quotients: vec![None; classes.len()],
            classes,
            sorted: vec![Vec::new(); eq_terms.len()],
            eq_terms,
            keys: Vec::new(),
            key_range: vec![(0, 0); terms],
        }
    }
}

impl BodyBuilder for PolyBuilder {
    fn build(&mut self, _sigma: &[usize], inv: &[usize], out: &mut Vec<u8>) -> usize {
        let PolyBuilder { vf, term_exps, term_class, classes, eq_terms, quotients, keys, key_range, sorted } =
            self;
        keys.clear();
        for (t, exps) in term_exps.iter().enumerate() {
            let start = keys.len();
            push_key(keys, exps, inv);
            key_range[t] = (start, keys.len());
        }
        // New equation j is input equation inv[j] (VF); its terms in monomial order. Keys are
        // distinct within one polynomial, so the order is total.
        for (j, list) in sorted.iter_mut().enumerate() {
            let old = if *vf { inv[j] } else { j };
            list.clear();
            list.extend_from_slice(&eq_terms[old]);
            let (k, kr) = (&*keys, &*key_range);
            list.sort_unstable_by(|&a, &b| k[kr[a].0..kr[a].1].cmp(&k[kr[b].0..kr[b].1]));
        }
        // lambda: the coefficient of the first monomial of the lowest-index nonzero equation.
        let lam = sorted.iter().find_map(|list| list.first()).map_or(NO_LAMBDA, |&t| term_class[t]);
        if lam == NO_LAMBDA {
            // Every equation is zero: nothing is divided and nothing is written but the labels.
            if *vf {
                for j in 0..sorted.len() {
                    if j > 0 {
                        out.push(b';');
                    }
                    out.push(b'E');
                    push_decimal(out, j);
                    out.push(b':');
                }
            }
            return NO_LAMBDA;
        }
        if quotients[lam].is_none() {
            let l = &classes[lam];
            quotients[lam] = Some(
                classes.iter().map(|c| c.div(l).expect("lambda is nonzero").text()).collect(),
            );
        }
        let q = quotients[lam].as_ref().expect("filled above");
        for (j, list) in sorted.iter().enumerate() {
            if *vf {
                if j > 0 {
                    out.push(b';');
                }
                out.push(b'E');
                push_decimal(out, j);
                out.push(b':');
            }
            for (idx, &t) in list.iter().enumerate() {
                if idx > 0 {
                    out.push(b'|');
                }
                out.extend_from_slice(&q[term_class[t]]);
                let (s, e) = key_range[t];
                if e > s {
                    out.push(b'*');
                    out.extend_from_slice(&keys[s..e]);
                }
            }
        }
        lam
    }

    fn lambda(&self, token: usize) -> Rational {
        if token == NO_LAMBDA {
            Rational::one()
        } else {
            self.classes[token].clone()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// IF: reduced row echelon form of the span, with columns in the renamed monomial order.
// ---------------------------------------------------------------------------------------------
//
// For a column order, the RREF's pivot columns are the greedy (leftmost) basis of the column
// matroid, and the RREF row with pivot p is the unique vector of the span that is 1 at p and 0
// at the other pivots. So per sigma: sort the columns by renamed key, pick the greedy basis
// using cached independence tests, and fetch (or compute once) the rows for that pivot set.

/// Gauss-Jordan elimination trying pivot columns in `col_order`; returns the pivot columns in
/// the order found and truncates `rows` to the nonzero rows (row i has its pivot at the i-th
/// returned column, with 1 there and 0 in the other returned columns).
fn gauss_jordan(rows: &mut Vec<Vec<Rational>>, col_order: &[usize]) -> Vec<usize> {
    let mut pivots = Vec::new();
    let mut r = 0;
    for &c in col_order {
        if r == rows.len() {
            break;
        }
        let Some(p) = (r..rows.len()).find(|&i| !rows[i][c].is_zero()) else {
            continue;
        };
        rows.swap(r, p);
        let pivot = rows[r][c].clone();
        if !pivot.is_one() {
            for x in rows[r].iter_mut() {
                *x = x.div(&pivot).expect("pivot is nonzero");
            }
        }
        let prow = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i == r || row[c].is_zero() {
                continue;
            }
            let f = row[c].clone();
            for (x, y) in row.iter_mut().zip(prow.iter()) {
                if !y.is_zero() {
                    *x = x.sub(&f.mul(y));
                }
            }
        }
        pivots.push(c);
        r += 1;
    }
    // When every column is offered, the rows past r are zero. Callers that offer only some
    // columns either offer a basis of the column space (so r is the number of rows and nothing
    // is dropped) or only count the pivots.
    rows.truncate(r);
    pivots
}

/// One RREF row: its pivot column and, per column, the entry's text (None where zero).
type TextRow = (usize, Vec<Option<Vec<u8>>>);

struct SpanBuilder {
    col_exps: Vec<Monomial>,
    /// Rank of the span.
    k: usize,
    /// A basis of the span: k rows over the columns.
    basis: Vec<Vec<Rational>>,
    /// Independence of a set of columns (as a bitset), cached.
    indep: HashMap<Vec<u64>, bool>,
    /// The RREF rows for a pivot set (as a bitset), cached.
    pivot_rows: HashMap<Vec<u64>, Vec<TextRow>>,
    keys: Vec<u8>,
    key_range: Vec<(usize, usize)>,
    order: Vec<usize>,
    chosen: Vec<usize>,
    bits: Vec<u64>,
}

impl SpanBuilder {
    fn new(gens: &[Poly]) -> SpanBuilder {
        let mut col_of: HashMap<&Monomial, usize> = HashMap::new();
        let mut col_exps: Vec<Monomial> = Vec::new();
        for g in gens {
            for t in &g.terms {
                col_of.entry(&t.mono).or_insert_with(|| {
                    col_exps.push(t.mono.clone());
                    col_exps.len() - 1
                });
            }
        }
        let m = col_exps.len();
        let mut rows: Vec<Vec<Rational>> = gens
            .iter()
            .filter(|g| !g.is_zero())
            .map(|g| {
                let mut row = vec![Rational::zero(); m];
                for t in &g.terms {
                    row[col_of[&t.mono]] = t.coef.clone();
                }
                row
            })
            .collect();
        let all: Vec<usize> = (0..m).collect();
        gauss_jordan(&mut rows, &all);
        let k = rows.len();
        let words = m.div_ceil(64).max(1);
        SpanBuilder {
            col_exps,
            k,
            basis: rows,
            indep: HashMap::new(),
            pivot_rows: HashMap::new(),
            keys: Vec::new(),
            key_range: vec![(0, 0); m],
            order: Vec::with_capacity(m),
            chosen: Vec::with_capacity(k),
            bits: vec![0; words],
        }
    }
}

/// Whether the given columns of the basis are linearly independent.
fn columns_independent(basis: &[Vec<Rational>], cols: &[usize]) -> bool {
    let mut sub: Vec<Vec<Rational>> =
        basis.iter().map(|row| cols.iter().map(|&c| row[c].clone()).collect()).collect();
    let order: Vec<usize> = (0..cols.len()).collect();
    gauss_jordan(&mut sub, &order).len() == cols.len()
}

/// The RREF rows of the span for a pivot set: for each pivot column, its row with the entries
/// written as text (None where zero).
fn rows_for_pivots(basis: &[Vec<Rational>], pivots: &[usize]) -> Vec<TextRow> {
    let mut rows = basis.to_vec();
    let found = gauss_jordan(&mut rows, pivots);
    assert_eq!(found.len(), pivots.len(), "pivot set is not a basis of the column space");
    found
        .into_iter()
        .zip(rows)
        .map(|(p, row)| (p, row.iter().map(|x| if x.is_zero() { None } else { Some(x.text()) }).collect()))
        .collect()
}

impl BodyBuilder for SpanBuilder {
    fn build(&mut self, _sigma: &[usize], inv: &[usize], out: &mut Vec<u8>) -> usize {
        let SpanBuilder { col_exps, k, basis, indep, pivot_rows, keys, key_range, order, chosen, bits } = self;
        if *k == 0 {
            return NO_LAMBDA; // an empty span has an empty body
        }
        keys.clear();
        for (c, exps) in col_exps.iter().enumerate() {
            let start = keys.len();
            push_key(keys, exps, inv);
            key_range[c] = (start, keys.len());
        }
        order.clear();
        order.extend(0..col_exps.len());
        {
            let (kb, kr) = (&*keys, &*key_range);
            order.sort_unstable_by(|&a, &b| kb[kr[a].0..kr[a].1].cmp(&kb[kr[b].0..kr[b].1]));
        }
        // Greedy pivot columns, left to right.
        chosen.clear();
        bits.iter_mut().for_each(|w| *w = 0);
        for &c in order.iter() {
            if chosen.len() == *k {
                break;
            }
            bits[c / 64] |= 1u64 << (c % 64);
            let independent = match indep.get(bits.as_slice()) {
                Some(&v) => v,
                None => {
                    let mut cols = chosen.clone();
                    cols.push(c);
                    let v = columns_independent(basis, &cols);
                    indep.insert(bits.clone(), v);
                    v
                }
            };
            if independent {
                chosen.push(c);
            } else {
                bits[c / 64] &= !(1u64 << (c % 64));
            }
        }
        assert_eq!(chosen.len(), *k, "greedy basis has the rank of the span");
        if !pivot_rows.contains_key(bits.as_slice()) {
            let rows = rows_for_pivots(basis, chosen);
            pivot_rows.insert(bits.clone(), rows);
        }
        let rows = &pivot_rows[bits.as_slice()];
        // Rows in the order of their pivot columns; each row's terms in monomial order.
        for (ri, &p) in chosen.iter().enumerate() {
            if ri > 0 {
                out.push(b';');
            }
            let row = &rows.iter().find(|(q, _)| *q == p).expect("row for every pivot").1;
            let mut first = true;
            for &c in order.iter() {
                if let Some(text) = &row[c] {
                    if !first {
                        out.push(b'|');
                    }
                    first = false;
                    out.extend_from_slice(text);
                    let (s, e) = key_range[c];
                    if e > s {
                        out.push(b'*');
                        out.extend_from_slice(&keys[s..e]);
                    }
                }
            }
        }
        NO_LAMBDA
    }

    fn lambda(&self, _token: usize) -> Rational {
        Rational::one()
    }
}

// ---------------------------------------------------------------------------------------------
// PH: rename columns, scale each row by |first nonzero a_j|, sort, collapse duplicates.
// ---------------------------------------------------------------------------------------------

/// A row divided by one positive number: the texts of every a_i (by input column i) and of b.
type ScaledRow = (Vec<Vec<u8>>, Vec<u8>);

struct PhRow {
    /// Input columns j with a_j != 0.
    nonzero: Vec<usize>,
    /// For each input column j with a_j != 0: the row divided by |a_j|.
    scaled: Vec<Option<ScaledRow>>,
}

struct PolyhedronBuilder {
    n: usize,
    rows: Vec<PhRow>,
    scratch: Vec<u8>,
    ranges: Vec<(usize, usize)>,
}

impl PolyhedronBuilder {
    fn new(n: usize, rows: &[Row]) -> PolyhedronBuilder {
        let rows = rows
            .iter()
            .map(|row| {
                let nonzero: Vec<usize> = (0..n).filter(|&j| !row.a[j].is_zero()).collect();
                let mut scaled = vec![None; n];
                for &j in &nonzero {
                    let d = row.a[j].abs();
                    let a = row.a.iter().map(|x| x.div(&d).expect("nonzero").text()).collect();
                    let b = row.b.div(&d).expect("nonzero").text();
                    scaled[j] = Some((a, b));
                }
                PhRow { nonzero, scaled }
            })
            .collect();
        PolyhedronBuilder { n, rows, scratch: Vec::new(), ranges: Vec::new() }
    }
}

impl BodyBuilder for PolyhedronBuilder {
    fn build(&mut self, sigma: &[usize], inv: &[usize], out: &mut Vec<u8>) -> usize {
        let PolyhedronBuilder { n, rows, scratch, ranges } = self;
        scratch.clear();
        ranges.clear();
        for row in rows.iter() {
            // The first nonzero entry in the new index order is the input column j with the
            // smallest sigma(j) among the nonzero ones.
            let j = *row.nonzero.iter().min_by_key(|&&j| sigma[j]).expect("row has a nonzero a_j");
            let (a, b) = row.scaled[j].as_ref().expect("scaled for every nonzero column");
            let start = scratch.len();
            for (i, &src) in inv.iter().enumerate().take(*n) {
                if i > 0 {
                    scratch.push(b',');
                }
                scratch.extend_from_slice(&a[src]);
            }
            scratch.extend_from_slice(b"<=");
            scratch.extend_from_slice(b);
            ranges.push((start, scratch.len()));
        }
        let s = &*scratch;
        ranges.sort_unstable_by(|x, y| s[x.0..x.1].cmp(&s[y.0..y.1]));
        ranges.dedup_by(|x, y| s[x.0..x.1] == s[y.0..y.1]);
        for (idx, r) in ranges.iter().enumerate() {
            if idx > 0 {
                out.push(b';');
            }
            out.extend_from_slice(&s[r.0..r.1]);
        }
        NO_LAMBDA
    }

    fn lambda(&self, _token: usize) -> Rational {
        Rational::one()
    }
}

// ---------------------------------------------------------------------------------------------
// OT: T'[sigma(a)][sigma(b)] = sigma(T[a][b]).
// ---------------------------------------------------------------------------------------------

struct TableBuilder {
    n: usize,
    table: Vec<usize>,
}

impl BodyBuilder for TableBuilder {
    fn build(&mut self, sigma: &[usize], inv: &[usize], out: &mut Vec<u8>) -> usize {
        let n = self.n;
        for a in 0..n {
            for b in 0..n {
                if a > 0 || b > 0 {
                    out.push(b',');
                }
                // T'[a][b] = sigma(T[inv a][inv b])
                push_decimal(out, sigma[self.table[inv[a] * n + inv[b]]]);
            }
        }
        NO_LAMBDA
    }

    fn lambda(&self, _token: usize) -> Rational {
        Rational::one()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_in_lexicographic_order() {
        let mut p = vec![0, 1, 2];
        let mut seen = vec![p.clone()];
        while next_permutation(&mut p) {
            seen.push(p.clone());
        }
        assert_eq!(
            seen,
            vec![vec![0, 1, 2], vec![0, 2, 1], vec![1, 0, 2], vec![1, 2, 0], vec![2, 0, 1], vec![2, 1, 0]]
        );
        let mut one = vec![0];
        assert!(!next_permutation(&mut one));
        let mut p8: Vec<usize> = (0..8).collect();
        let mut count = 1;
        while next_permutation(&mut p8) {
            count += 1;
        }
        assert_eq!(count, 40320);
    }

    #[test]
    fn decimal_and_key_writing() {
        let mut out = Vec::new();
        push_decimal(&mut out, 0);
        push_decimal(&mut out, 7);
        push_decimal(&mut out, 1234);
        assert_eq!(out, b"071234");
        // x0^2 * x2^10 renamed by sigma = (2, 0, 1): x0 -> x2, x2 -> x1, so x1^10 * x2^2.
        let exps: Monomial = vec![b"2".to_vec(), Vec::new(), b"10".to_vec()];
        let sigma = [2usize, 0, 1];
        let mut inv = [0usize; 3];
        for (i, &s) in sigma.iter().enumerate() {
            inv[s] = i;
        }
        let mut key = Vec::new();
        push_key(&mut key, &exps, &inv);
        assert_eq!(key, b"x1^10*x2^2");
    }
}
