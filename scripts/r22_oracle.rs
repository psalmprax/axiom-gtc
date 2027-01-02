//! Independent exhaustive fault-history decoder for the ten-location R21 fixture.
//! Input: ten mask/percentage pairs per line. Output: 56 risk numerators
//! in lexicographic detector order, each over 100^10.
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let v: Vec<usize> = line.unwrap().split_whitespace()
            .map(|x| x.parse().expect("unsigned integer")).collect();
        assert_eq!(v.len(), 20);
        assert!(v.chunks_exact(2).all(|p| p[0] < 512 && p[1] <= 100));
        let mut joint = [0u128; 512];
        for history in 0..1024usize {
            let (mut signature, mut mass) = (0usize, 1u128);
            for (j, pair) in v.chunks_exact(2).enumerate() {
                let p = pair[1] as u128;
                if history & (1 << j) != 0 {
                    signature ^= pair[0];
                    mass *= p;
                } else {
                    mass *= 100 - p;
                }
            }
            joint[signature] += mass;
        }
        assert_eq!(joint.iter().sum::<u128>(), 100u128.pow(10));
        let mut risks = Vec::new();
        for a in 0..6 {
            for b in a+1..7 {
                for c in b+1..8 {
                    let mut bins = [[0u128; 2]; 8];
                    for (sig, mass) in joint.iter().enumerate() {
                        let key = ((sig >> a) & 1) | (((sig >> b) & 1) << 1)
                            | (((sig >> c) & 1) << 2);
                        bins[key][sig >> 8] += *mass;
                    }
                    risks.push(bins.iter().map(|p| p[0].min(p[1])).sum::<u128>().to_string());
                }
            }
        }
        println!("{}", risks.join(" "));
    }
}
