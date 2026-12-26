//! Randomized checks of the hand-written big integers: against i128 arithmetic where values fit,
//! against a bit-by-bit long division written here (an oracle for Knuth's Algorithm D), and
//! against algebraic identities for large values.

mod common;

use common::Rng;
use skeleton_canon::bigint::BigInt;
use std::cmp::Ordering;

/// A random magnitude of 0..=max_limbs limbs, with limbs often at the edges (0, 1, 2^31,
/// 2^32-1), the values that stress carries and the quotient estimate.
fn rand_big(rng: &mut Rng, max_limbs: usize) -> BigInt {
    let len = rng.below(max_limbs + 1);
    let limbs: Vec<u32> = (0..len)
        .map(|_| match rng.below(6) {
            0 => 0,
            1 => 1,
            2 => 0x8000_0000,
            3 => 0xffff_ffff,
            4 => 0x7fff_ffff,
            _ => rng.next_u64() as u32,
        })
        .collect();
    BigInt::from_limbs(rng.chance(1, 2), limbs)
}

/// Shift-and-subtract long division on magnitudes, one bit at a time.
fn slow_divmod(u: &BigInt, v: &BigInt) -> (BigInt, BigInt) {
    let (u, v) = (u.abs(), v.abs());
    let bits = u.limbs().len() * 32;
    let two = BigInt::from_u64(2);
    let mut q = BigInt::zero();
    let mut r = BigInt::zero();
    for i in (0..bits).rev() {
        let bit = (u.limbs()[i / 32] >> (i % 32)) & 1;
        r = r.mul(&two).add(&BigInt::from_u64(bit as u64));
        q = q.mul(&two);
        if r.cmp(&v) != Ordering::Less {
            r = r.sub(&v);
            q = q.add(&BigInt::one());
        }
    }
    (q, r)
}

#[test]
fn agrees_with_i128() {
    let mut rng = Rng::new(0xB16_0001);
    for _ in 0..20_000 {
        let a = (rng.next_u64() as i64 >> rng.below(64)) as i128;
        let b = (rng.next_u64() as i64 >> rng.below(64)) as i128;
        let (ba, bb) = (BigInt::from_i128(a), BigInt::from_i128(b));
        assert_eq!(ba.add(&bb).to_i128(), Some(a + b));
        assert_eq!(ba.sub(&bb).to_i128(), Some(a - b));
        assert_eq!(ba.mul(&bb).to_i128(), Some(a * b));
        assert_eq!(ba.cmp(&bb), a.cmp(&b));
        assert_eq!(ba.to_decimal(), a.to_string());
        assert_eq!(BigInt::parse_decimal(&a.to_string()), Some(ba.clone()));
        if b != 0 {
            let (q, r) = ba.div_rem(&bb);
            assert_eq!((q.to_i128(), r.to_i128()), (Some(a / b), Some(a % b)), "{} / {}", a, b);
            let g = BigInt::gcd(&ba, &bb).to_i128().unwrap();
            let (mut x, mut y) = (a.abs(), b.abs());
            while y != 0 {
                let t = x % y;
                x = y;
                y = t;
            }
            assert_eq!(g, x);
        }
    }
}

#[test]
fn division_agrees_with_bitwise_long_division() {
    let mut rng = Rng::new(0xB16_0002);
    for _ in 0..3_000 {
        let u = rand_big(&mut rng, 7);
        let mut v = rand_big(&mut rng, 4);
        if v.is_zero() {
            v = BigInt::one();
        }
        let (q, r) = u.div_rem(&v);
        let (sq, sr) = slow_divmod(&u, &v);
        assert_eq!(q.abs(), sq, "{:?} / {:?}", u, v);
        assert_eq!(r.abs(), sr, "{:?} % {:?}", u, v);
        assert_eq!(q.mul(&v).add(&r), u);
        assert!(r.abs() < v.abs());
        assert!(r.is_zero() || r.is_negative() == u.is_negative());
    }
}

#[test]
fn identities_on_large_values() {
    let mut rng = Rng::new(0xB16_0003);
    for _ in 0..500 {
        let a = rand_big(&mut rng, 24);
        let b = rand_big(&mut rng, 16);
        let c = rand_big(&mut rng, 8);
        assert_eq!(a.add(&b).sub(&b), a);
        assert_eq!(a.mul(&b.add(&c)), a.mul(&b).add(&a.mul(&c)));
        assert_eq!(BigInt::parse_decimal(&a.to_decimal()), Some(a.clone()));
        if !b.is_zero() {
            assert_eq!(a.mul(&b).div_exact(&b), a);
            let g = BigInt::gcd(&a, &b);
            assert!(a.div_rem(&g).1.is_zero() && b.div_rem(&g).1.is_zero());
            let (a1, b1) = (a.div_exact(&g), b.div_exact(&g));
            assert!(BigInt::gcd(&a1, &b1).is_one());
        }
    }
}
