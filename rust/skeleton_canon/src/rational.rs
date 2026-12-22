//! Exact rationals over [`BigInt`], always in lowest terms with a positive denominator.

use std::cmp::Ordering;
use std::fmt;

use crate::bigint::BigInt;

/// An exact rational p/q with gcd(|p|, q) = 1 and q >= 1; zero is 0/1. The representation is
/// unique, so the derived equality and hashing are numeric.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Rational {
    num: BigInt,
    den: BigInt,
}

impl Rational {
    pub fn zero() -> Rational {
        Rational { num: BigInt::zero(), den: BigInt::one() }
    }

    pub fn one() -> Rational {
        Rational { num: BigInt::one(), den: BigInt::one() }
    }

    pub fn from_integer(num: BigInt) -> Rational {
        Rational { num, den: BigInt::one() }
    }

    /// num/den reduced to lowest terms; None when den is zero.
    pub fn new(num: BigInt, den: BigInt) -> Option<Rational> {
        if den.is_zero() {
            return None;
        }
        if den.is_negative() {
            Some(Rational::reduce(num.neg(), den.neg()))
        } else {
            Some(Rational::reduce(num, den))
        }
    }

    /// n/d from machine integers (a convenience for tests); None when d is zero.
    pub fn from_i64s(n: i64, d: i64) -> Option<Rational> {
        Rational::new(BigInt::from_i64(n), BigInt::from_i64(d))
    }

    /// Reduces num/den for den > 0.
    fn reduce(num: BigInt, den: BigInt) -> Rational {
        debug_assert!(den.is_positive());
        if num.is_zero() {
            return Rational::zero();
        }
        if den.is_one() {
            return Rational { num, den };
        }
        let g = BigInt::gcd(&num, &den);
        if g.is_one() {
            Rational { num, den }
        } else {
            Rational { num: num.div_exact(&g), den: den.div_exact(&g) }
        }
    }

    pub fn numer(&self) -> &BigInt {
        &self.num
    }

    pub fn denom(&self) -> &BigInt {
        &self.den
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    pub fn is_negative(&self) -> bool {
        self.num.is_negative()
    }

    pub fn is_positive(&self) -> bool {
        self.num.is_positive()
    }

    /// -self.
    pub fn neg(&self) -> Rational {
        Rational { num: self.num.neg(), den: self.den.clone() }
    }

    /// |self|.
    pub fn abs(&self) -> Rational {
        Rational { num: self.num.abs(), den: self.den.clone() }
    }

    /// self + other.
    pub fn add(&self, other: &Rational) -> Rational {
        if self.den == other.den {
            return Rational::reduce(self.num.add(&other.num), self.den.clone());
        }
        Rational::reduce(
            self.num.mul(&other.den).add(&other.num.mul(&self.den)),
            self.den.mul(&other.den),
        )
    }

    /// self - other.
    pub fn sub(&self, other: &Rational) -> Rational {
        self.add(&other.neg())
    }

    /// self * other.
    pub fn mul(&self, other: &Rational) -> Rational {
        Rational::reduce(self.num.mul(&other.num), self.den.mul(&other.den))
    }

    /// self / other; None when other is zero.
    pub fn div(&self, other: &Rational) -> Option<Rational> {
        if other.is_zero() {
            return None;
        }
        Rational::new(self.num.mul(&other.den), self.den.mul(&other.num))
    }

    /// Appends the text of section 3: `p/q` in decimal, always with `/q`, `-` only when p < 0.
    pub fn write_text(&self, out: &mut Vec<u8>) {
        self.num.write_decimal(out);
        out.push(b'/');
        self.den.write_decimal(out);
    }

    /// The text of section 3 as bytes.
    pub fn text(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_text(&mut out);
        out
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Rational) -> Ordering {
        // Denominators are positive, so cross-multiplying keeps the order.
        self.num.mul(&other.den).cmp(&other.num.mul(&self.den))
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Rational) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::from_i64s(n, d).unwrap()
    }

    #[test]
    fn lowest_terms_and_text() {
        assert_eq!(q(6, 4).to_string(), "3/2");
        assert_eq!(q(-6, 4).to_string(), "-3/2");
        assert_eq!(q(6, -4).to_string(), "-3/2");
        assert_eq!(q(-6, -4).to_string(), "3/2");
        assert_eq!(q(0, 7).to_string(), "0/1");
        assert_eq!(q(0, -7).to_string(), "0/1");
        assert_eq!(q(5, 1).to_string(), "5/1");
        assert!(Rational::from_i64s(1, 0).is_none());
    }

    #[test]
    fn field_operations() {
        assert_eq!(q(1, 2).add(&q(1, 3)), q(5, 6));
        assert_eq!(q(1, 2).sub(&q(1, 2)), Rational::zero());
        assert_eq!(q(-2, 3).mul(&q(9, 4)), q(-3, 2));
        assert_eq!(q(2, 3).div(&q(-4, 9)).unwrap(), q(-3, 2));
        assert!(q(2, 3).div(&Rational::zero()).is_none());
        assert!(q(-1, 2) < q(1, 3));
        assert!(q(2, 3) > q(3, 5));
    }
}
