//! Arbitrary-precision signed integers, written by hand for this crate (standard library only).
//!
//! Representation: sign and magnitude. The magnitude is a little-endian vector of base-2^32
//! limbs with no high zero limbs; zero is the empty vector and is never negative. Because the
//! representation of every value is unique, the derived equality and hashing are numeric.
//! Division is Knuth's Algorithm D (TAOCP vol. 2, 4.3.1). Nothing here refuses a value for its
//! size: the only panics are division by zero and a broken internal invariant.

use std::cmp::Ordering;
use std::fmt;

/// A signed integer of unbounded size.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct BigInt {
    negative: bool,
    mag: Vec<u32>,
}

/// 10^9, the largest power of ten below 2^32: decimal text is converted nine digits at a time.
const DECIMAL_CHUNK: u32 = 1_000_000_000;

// ---------------------------------------------------------------------------------------------
// Magnitude arithmetic on little-endian limb slices.
// ---------------------------------------------------------------------------------------------

fn trim(v: &mut Vec<u32>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

/// Compares two trimmed magnitudes.
fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len() + 1);
    let mut carry = 0u64;
    for (i, &x) in long.iter().enumerate() {
        let y = if i < short.len() { short[i] as u64 } else { 0 };
        let s = x as u64 + y + carry;
        out.push(s as u32);
        carry = s >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

/// a - b, for a >= b.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    debug_assert!(cmp_mag(a, b) != Ordering::Less);
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0u64;
    for (i, &x) in a.iter().enumerate() {
        let y = if i < b.len() { b[i] as u64 } else { 0 };
        // x - y - borrow lies in [-2^32, 2^32); wrapped into u64 a negative value has bit 63 set.
        let d = (x as u64).wrapping_sub(y).wrapping_sub(borrow);
        out.push(d as u32);
        borrow = d >> 63;
    }
    assert!(borrow == 0, "sub_mag: subtrahend larger than minuend");
    trim(&mut out);
    out
}

fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let x = x as u64;
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            // (2^32-1)^2 + 2(2^32-1) = 2^64 - 1: no overflow.
            let t = x * y as u64 + out[i + j] as u64 + carry;
            out[i + j] = t as u32;
            carry = t >> 32;
        }
        // out[i + b.len()] has not been written yet in this or any earlier row.
        out[i + b.len()] = carry as u32;
    }
    trim(&mut out);
    out
}

/// In place: mag = mag * m + a.
fn mul_small_add(mag: &mut Vec<u32>, m: u32, a: u32) {
    let mut carry = a as u64;
    for limb in mag.iter_mut() {
        let t = *limb as u64 * m as u64 + carry;
        *limb = t as u32;
        carry = t >> 32;
    }
    if carry != 0 {
        mag.push(carry as u32);
    }
}

/// (a / d, a % d) for a one-limb divisor d != 0.
fn divmod_small(a: &[u32], d: u32) -> (Vec<u32>, u32) {
    assert!(d != 0, "division by zero");
    let d = d as u64;
    let mut q = vec![0u32; a.len()];
    let mut r = 0u64;
    for i in (0..a.len()).rev() {
        let cur = (r << 32) | a[i] as u64; // r < d < 2^32
        q[i] = (cur / d) as u32;
        r = cur % d;
    }
    trim(&mut q);
    (q, r as u32)
}

/// (u / v, u % v) for trimmed magnitudes, v != 0: Knuth's Algorithm D.
fn divmod_mag(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    assert!(!v.is_empty(), "division by zero");
    if cmp_mag(u, v) == Ordering::Less {
        return (Vec::new(), u.to_vec());
    }
    if v.len() == 1 {
        let (q, r) = divmod_small(u, v[0]);
        return (q, if r == 0 { Vec::new() } else { vec![r] });
    }
    let n = v.len();
    let m = u.len(); // m >= n >= 2 here
    const B: u64 = 1 << 32;

    // D1: normalize so that the divisor's top limb has its high bit set.
    let s = v[n - 1].leading_zeros(); // 0..=31 since v[n-1] != 0
    let mut vn = vec![0u32; n];
    for i in (1..n).rev() {
        vn[i] = (v[i] << s) | ((v[i - 1] as u64) >> (32 - s)) as u32;
    }
    vn[0] = v[0] << s;
    let mut un = vec![0u32; m + 1];
    un[m] = ((u[m - 1] as u64) >> (32 - s)) as u32;
    for i in (1..m).rev() {
        un[i] = (u[i] << s) | ((u[i - 1] as u64) >> (32 - s)) as u32;
    }
    un[0] = u[0] << s;

    let vtop = vn[n - 1] as u64;
    let vnext = vn[n - 2] as u64;
    let mut q = vec![0u32; m - n + 1];
    for j in (0..=(m - n)).rev() {
        // D3: estimate the quotient limb; it is too large by at most 2 and the test below
        // removes almost every overestimate.
        let num = ((un[j + n] as u64) << 32) | un[j + n - 1] as u64;
        let mut qhat = num / vtop;
        let mut rhat = num % vtop;
        while qhat >= B || qhat * vnext > ((rhat << 32) | un[j + n - 2] as u64) {
            qhat -= 1;
            rhat += vtop;
            if rhat >= B {
                break;
            }
        }
        // D4: multiply and subtract qhat * vn from un[j .. j+n].
        let mut k: i64 = 0;
        for i in 0..n {
            let p = qhat * vn[i] as u64;
            let t = un[i + j] as i64 - k - (p & 0xFFFF_FFFF) as i64;
            un[i + j] = t as u32;
            k = (p >> 32) as i64 - (t >> 32);
        }
        let t = un[j + n] as i64 - k;
        un[j + n] = t as u32;
        // D5/D6: if the result went negative, qhat was one too large: add the divisor back.
        if t < 0 {
            q[j] = (qhat - 1) as u32;
            let mut c = 0u64;
            for i in 0..n {
                let s2 = un[i + j] as u64 + vn[i] as u64 + c;
                un[i + j] = s2 as u32;
                c = s2 >> 32;
            }
            un[j + n] = un[j + n].wrapping_add(c as u32);
        } else {
            q[j] = qhat as u32;
        }
    }
    // D8: the remainder is un[0..n] shifted back.
    let mut r = vec![0u32; n];
    for i in 0..n - 1 {
        r[i] = (un[i] >> s) | ((un[i + 1] as u64) << (32 - s)) as u32;
    }
    r[n - 1] = un[n - 1] >> s;
    trim(&mut q);
    trim(&mut r);
    (q, r)
}

// ---------------------------------------------------------------------------------------------
// Signed integers.
// ---------------------------------------------------------------------------------------------

impl BigInt {
    pub fn zero() -> BigInt {
        BigInt { negative: false, mag: Vec::new() }
    }

    pub fn one() -> BigInt {
        BigInt { negative: false, mag: vec![1] }
    }

    /// Builds a value from a sign and little-endian limbs (high zero limbs allowed).
    pub fn from_limbs(negative: bool, mut limbs: Vec<u32>) -> BigInt {
        trim(&mut limbs);
        let negative = negative && !limbs.is_empty();
        BigInt { negative, mag: limbs }
    }

    /// The magnitude's little-endian limbs, without high zero limbs.
    pub fn limbs(&self) -> &[u32] {
        &self.mag
    }

    pub fn from_u128(mut v: u128) -> BigInt {
        let mut mag = Vec::new();
        while v != 0 {
            mag.push(v as u32);
            v >>= 32;
        }
        BigInt { negative: false, mag }
    }

    pub fn from_i128(v: i128) -> BigInt {
        let m = BigInt::from_u128(v.unsigned_abs());
        if v < 0 {
            m.neg()
        } else {
            m
        }
    }

    pub fn from_u64(v: u64) -> BigInt {
        BigInt::from_u128(v as u128)
    }

    pub fn from_i64(v: i64) -> BigInt {
        BigInt::from_i128(v as i128)
    }

    /// The value as an i128, if it fits.
    pub fn to_i128(&self) -> Option<i128> {
        if self.mag.len() > 4 {
            return None;
        }
        let mut v: u128 = 0;
        for &limb in self.mag.iter().rev() {
            v = (v << 32) | limb as u128;
        }
        if self.negative {
            if v <= (i128::MAX as u128) + 1 {
                Some((v as i128).wrapping_neg())
            } else {
                None
            }
        } else if v <= i128::MAX as u128 {
            Some(v as i128)
        } else {
            None
        }
    }

    pub fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    pub fn is_one(&self) -> bool {
        !self.negative && self.mag.len() == 1 && self.mag[0] == 1
    }

    pub fn is_negative(&self) -> bool {
        self.negative
    }

    pub fn is_positive(&self) -> bool {
        !self.negative && !self.mag.is_empty()
    }

    /// -self.
    pub fn neg(&self) -> BigInt {
        BigInt::from_limbs(!self.negative, self.mag.clone())
    }

    /// |self|.
    pub fn abs(&self) -> BigInt {
        BigInt { negative: false, mag: self.mag.clone() }
    }

    /// self + other.
    pub fn add(&self, other: &BigInt) -> BigInt {
        if self.negative == other.negative {
            return BigInt::from_limbs(self.negative, add_mag(&self.mag, &other.mag));
        }
        match cmp_mag(&self.mag, &other.mag) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt::from_limbs(self.negative, sub_mag(&self.mag, &other.mag)),
            Ordering::Less => BigInt::from_limbs(other.negative, sub_mag(&other.mag, &self.mag)),
        }
    }

    /// self - other.
    pub fn sub(&self, other: &BigInt) -> BigInt {
        self.add(&other.neg())
    }

    /// self * other.
    pub fn mul(&self, other: &BigInt) -> BigInt {
        BigInt::from_limbs(self.negative != other.negative, mul_mag(&self.mag, &other.mag))
    }

    /// Truncating division: (q, r) with self = q * divisor + r, |r| < |divisor|, and r zero or
    /// of the sign of self (the convention of Rust's `/` and `%`). Panics on a zero divisor.
    pub fn div_rem(&self, divisor: &BigInt) -> (BigInt, BigInt) {
        assert!(!divisor.is_zero(), "BigInt division by zero");
        let (q, r) = divmod_mag(&self.mag, &divisor.mag);
        (
            BigInt::from_limbs(self.negative != divisor.negative, q),
            BigInt::from_limbs(self.negative, r),
        )
    }

    /// self / divisor when the division is known to be exact.
    pub fn div_exact(&self, divisor: &BigInt) -> BigInt {
        let (q, r) = self.div_rem(divisor);
        assert!(r.is_zero(), "BigInt::div_exact: the division is not exact");
        q
    }

    /// The greatest common divisor of |a| and |b| (zero only when both are zero).
    pub fn gcd(a: &BigInt, b: &BigInt) -> BigInt {
        let mut x = a.mag.clone();
        let mut y = b.mag.clone();
        while !y.is_empty() {
            let (_, r) = divmod_mag(&x, &y);
            x = y;
            y = r;
        }
        BigInt { negative: false, mag: x }
    }

    /// Parses a non-empty string of ASCII decimal digits (leading zeros allowed here; the
    /// input grammar's own rules are checked by the parser). Returns None for anything else.
    pub fn from_decimal_digits(digits: &[u8]) -> Option<BigInt> {
        if digits.is_empty() || !digits.iter().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut mag = Vec::new();
        let head = digits.len() % 9;
        let mut start = 0;
        let mut len = if head == 0 { 9 } else { head };
        while start < digits.len() {
            let chunk = &digits[start..start + len];
            let mut value = 0u32;
            for &c in chunk {
                value = value * 10 + (c - b'0') as u32;
            }
            mul_small_add(&mut mag, 10u32.pow(len as u32), value);
            start += len;
            len = 9;
        }
        trim(&mut mag);
        Some(BigInt { negative: false, mag })
    }

    /// Parses an optional '-' followed by decimal digits (a test and tooling convenience).
    pub fn parse_decimal(text: &str) -> Option<BigInt> {
        let bytes = text.as_bytes();
        match bytes.first() {
            Some(b'-') => BigInt::from_decimal_digits(&bytes[1..]).map(|v| v.neg()),
            _ => BigInt::from_decimal_digits(bytes),
        }
    }

    /// Appends the decimal text ('-' for negatives, no leading zeros, "0" for zero).
    pub fn write_decimal(&self, out: &mut Vec<u8>) {
        if self.mag.is_empty() {
            out.push(b'0');
            return;
        }
        if self.negative {
            out.push(b'-');
        }
        let mut chunks: Vec<u32> = Vec::new();
        let mut cur = self.mag.clone();
        while !cur.is_empty() {
            let (q, r) = divmod_small(&cur, DECIMAL_CHUNK);
            chunks.push(r);
            cur = q;
        }
        let mut first = true;
        for &chunk in chunks.iter().rev() {
            let mut digits = [b'0'; 9];
            let mut x = chunk;
            for slot in digits.iter_mut().rev() {
                *slot = b'0' + (x % 10) as u8;
                x /= 10;
            }
            if first {
                let lead = digits.iter().position(|&d| d != b'0').unwrap_or(8);
                out.extend_from_slice(&digits[lead..]);
                first = false;
            } else {
                out.extend_from_slice(&digits);
            }
        }
    }

    /// The decimal text as a String.
    pub fn to_decimal(&self) -> String {
        let mut out = Vec::new();
        self.write_decimal(&mut out);
        String::from_utf8(out).expect("decimal text is ASCII")
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &BigInt) -> Ordering {
        match (self.negative, other.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => cmp_mag(&self.mag, &other.mag),
            (true, true) => cmp_mag(&other.mag, &self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &BigInt) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal())
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(s: &str) -> BigInt {
        BigInt::parse_decimal(s).unwrap()
    }

    #[test]
    fn decimal_round_trip_and_zero() {
        for s in ["0", "1", "-1", "999999999", "1000000000", "-1000000001", "4294967295", "4294967296",
                  "18446744073709551616", "-340282366920938463463374607431768211456",
                  "123456789012345678901234567890123456789012345678901234567890"] {
            assert_eq!(big(s).to_decimal(), s);
        }
        assert_eq!(BigInt::from_decimal_digits(b"000"), Some(BigInt::zero()));
        assert_eq!(BigInt::from_decimal_digits(b"0007").unwrap().to_decimal(), "7");
        assert!(BigInt::from_decimal_digits(b"").is_none());
        assert!(BigInt::from_decimal_digits(b"12a").is_none());
        assert!(!big("-0").is_negative());
    }

    #[test]
    fn knuth_d_add_back_cases() {
        // Hand-checked: in both cases the quotient limb estimate survives the two-limb test but
        // is one too large, so the add-back step (D6) runs.
        // u = 2^127 - 2^95, v = 2^95 + 1: q = 2^32 - 2, r = 2^95 - 2^32 + 2.
        let u = BigInt::from_limbs(false, vec![0, 0, 0x8000_0000, 0x7fff_ffff]);
        let v = BigInt::from_limbs(false, vec![1, 0, 0x8000_0000]);
        let (q, r) = u.div_rem(&v);
        assert_eq!(q.to_i128(), Some((1i128 << 32) - 2));
        assert_eq!(r.to_i128(), Some((1i128 << 95) - (1i128 << 32) + 2));
        // u = 2^95 + 3, v = 2^93 + 1 (normalization shift 2): q = 3, r = 2^93.
        let u = BigInt::from_limbs(false, vec![3, 0, 0x8000_0000]);
        let v = BigInt::from_limbs(false, vec![1, 0, 0x2000_0000]);
        let (q, r) = u.div_rem(&v);
        assert_eq!(q.to_i128(), Some(3));
        assert_eq!(r.to_i128(), Some(1i128 << 93));
    }

    #[test]
    fn knuth_d_extreme_limbs() {
        let cases: [(&[u32], &[u32]); 3] = [
            (&[0, 0xffff_fffe, 0, 0x8000_0000], &[0xffff, 0, 0x8000_0000]),
            (&[0, 0, 0x8000_0000], &[1, 0x8000_0000]),
            (&[0xffff_ffff; 6], &[0xffff_ffff, 0xffff_ffff, 1]),
        ];
        for (u, v) in cases {
            let ub = BigInt::from_limbs(false, u.to_vec());
            let vb = BigInt::from_limbs(false, v.to_vec());
            let (q, r) = ub.div_rem(&vb);
            assert_eq!(q.mul(&vb).add(&r), ub);
            assert!(r < vb && !r.is_negative());
        }
    }

    #[test]
    fn truncating_signs() {
        let (q, r) = big("-7").div_rem(&big("2"));
        assert_eq!((q.to_i128(), r.to_i128()), (Some(-3), Some(-1)));
        let (q, r) = big("7").div_rem(&big("-2"));
        assert_eq!((q.to_i128(), r.to_i128()), (Some(-3), Some(1)));
        let (q, r) = big("-7").div_rem(&big("-2"));
        assert_eq!((q.to_i128(), r.to_i128()), (Some(3), Some(-1)));
    }

    #[test]
    fn i128_extremes() {
        for v in [i128::MIN, i128::MIN + 1, -1, 0, 1, i128::MAX] {
            assert_eq!(BigInt::from_i128(v).to_i128(), Some(v));
            assert_eq!(BigInt::from_i128(v).to_decimal(), v.to_string());
        }
        assert_eq!(BigInt::from_i128(i128::MAX).add(&BigInt::one()).to_i128(), None);
    }
}
