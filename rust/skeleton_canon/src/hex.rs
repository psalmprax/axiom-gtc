//! Lowercase hexadecimal, the encoding of the batch interface (section 7).

const DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Lowercase hexadecimal of `bytes`.
pub fn encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
}

fn nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

/// Decodes lowercase hexadecimal. The batch interface says inputs are lowercase, so uppercase
/// digits, odd lengths and any other byte are refused.
pub fn decode_lower(text: &[u8]) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err(format!("hex input has odd length {}", text.len()));
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for (i, pair) in text.chunks_exact(2).enumerate() {
        match (nibble(pair[0]), nibble(pair[1])) {
            (Some(hi), Some(lo)) => out.push((hi << 4) | lo),
            _ => return Err(format!("not lowercase hexadecimal at offset {}", 2 * i)),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let bytes: Vec<u8> = (0..=255).collect();
        assert_eq!(decode_lower(encode(&bytes).as_bytes()).unwrap(), bytes);
        assert_eq!(encode(b"SKEL1\x02\x02"), "534b454c310202");
    }

    #[test]
    fn refusals() {
        assert!(decode_lower(b"abc").is_err());
        assert!(decode_lower(b"AB").is_err());
        assert!(decode_lower(b"0g").is_err());
        assert!(decode_lower(b"00\r").is_err());
        assert_eq!(decode_lower(b"").unwrap(), Vec::<u8>::new());
    }
}
