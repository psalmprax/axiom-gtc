//! Independent implementation (T-BS4) of the UMSD skeleton canonical form, version 1.1.
//!
//! Written from the specification alone (`umsd_skeleton_canonical_form_v1.1.md`, SHA-256
//! 839342570f40e117ee30469dcd36d3b2d5201020a4604f56fa1ba3a905dd001c), standard library only:
//! the big integers ([`bigint`]), rationals ([`rational`]) and SHA-256 ([`sha256`]) are written
//! in this crate. No floating point is used anywhere.
//!
//! The interface is that of section 7: [`canonicalize`], [`orbit_size`], [`canonical_sha`] and
//! [`explain`], plus [`batch_line`], one line of the batch mode the reference meets this
//! implementation through.

pub mod bigint;
pub mod canon;
pub mod hex;
pub mod parse;
pub mod rational;
pub mod sha256;

use std::fmt;

pub use parse::{Kind, System};
pub use rational::Rational;

/// Why an input was refused. Invalid input (section 6) always gives an error, never a form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    reason: String,
}

impl Error {
    pub fn new(reason: impl Into<String>) -> Error {
        Error { reason: reason.into() }
    }

    /// A one-line, human-readable reason.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for Error {}

/// Everything section 7 returns for one input, from a single pass over S_n.
#[derive(Clone, Debug)]
pub struct Analysis {
    pub kind: Kind,
    pub n: usize,
    /// `SKEL1` + kind byte + n byte + the smallest body over S_n.
    pub canonical: Vec<u8>,
    /// SHA-256 of `canonical`.
    pub digest: [u8; 32],
    /// The number of distinct bodies over S_n (n! / |automorphisms|).
    pub orbit_size: u64,
    /// sigma[i] = the canonical index of input variable i, for the lexicographically smallest
    /// sigma that gives the smallest body.
    pub sigma: Vec<usize>,
    /// The divisor used at that sigma (VF and PI; 1/1 for the other kinds and when nothing is
    /// divided).
    pub lambda: Rational,
}

/// Parses the input and runs the loop over S_n once.
pub fn analyze(input: &[u8]) -> Result<Analysis, Error> {
    let sys = parse::parse(input)?;
    let outcome = canon::canonical_outcome(&sys);
    let mut canonical = parse::header(sys.kind(), sys.n);
    canonical.extend_from_slice(&outcome.body);
    let digest = sha256::sha256(&canonical);
    Ok(Analysis {
        kind: sys.kind(),
        n: sys.n,
        canonical,
        digest,
        orbit_size: outcome.orbit_size,
        sigma: outcome.sigma,
        lambda: outcome.lambda,
    })
}

/// The canonical bytes of an input.
pub fn canonicalize(input: &[u8]) -> Result<Vec<u8>, Error> {
    Ok(analyze(input)?.canonical)
}

/// The number of distinct bodies over S_n.
pub fn orbit_size(input: &[u8]) -> Result<u64, Error> {
    Ok(analyze(input)?.orbit_size)
}

/// SHA-256 of the canonical bytes.
pub fn canonical_sha(input: &[u8]) -> Result<[u8; 32], Error> {
    Ok(analyze(input)?.digest)
}

/// (sigma, lambda) as section 7 defines them.
pub fn explain(input: &[u8]) -> Result<(Vec<usize>, Rational), Error> {
    let a = analyze(input)?;
    Ok((a.sigma, a.lambda))
}

/// The body (without header) of an input under one given sigma, and the divisor used there.
/// A diagnostic for minimizing divergences; `sigma` must be a permutation of 0..n.
pub fn body_under(input: &[u8], sigma: &[usize]) -> Result<(Vec<u8>, Rational), Error> {
    let sys = parse::parse(input)?;
    let mut seen = vec![false; sys.n];
    if sigma.len() != sys.n || !sigma.iter().all(|&s| s < sys.n && !std::mem::replace(&mut seen[s], true)) {
        return Err(Error::new(format!("sigma is not a permutation of 0..{}", sys.n)));
    }
    Ok(canon::body_at(&sys, sigma))
}

/// One line of batch mode: the input is the lowercase hexadecimal of the input bytes (without
/// the newline); the output is `hex(canonical bytes) TAB hex(digest) TAB orbit size TAB sigma
/// (comma-separated) TAB lambda`, or `ERROR TAB <reason>`.
pub fn batch_line(line: &[u8]) -> String {
    let result = hex::decode_lower(line).map_err(Error::new).and_then(|bytes| analyze(&bytes));
    match result {
        Ok(a) => {
            let sigma: Vec<String> = a.sigma.iter().map(|s| s.to_string()).collect();
            format!(
                "{}\t{}\t{}\t{}\t{}",
                hex::encode(&a.canonical),
                hex::encode(&a.digest),
                a.orbit_size,
                sigma.join(","),
                a.lambda
            )
        }
        Err(e) => format!("ERROR\t{}", e.reason().replace(['\t', '\n', '\r'], " ")),
    }
}
