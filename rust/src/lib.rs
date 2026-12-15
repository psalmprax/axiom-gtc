//! Bounded Rust kernel and safe consumer of the C++ ABI. Not a GMP replacement.
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

extern "C" {
    fn gtc_abi_version() -> u32;
    fn gtc_valuation(x: *const c_char, p: u32, out: *mut i64) -> i32;
    fn gtc_dot_i64_batch(a: *const i64, b: *const i64, count: usize, width: usize,
                         work: u64, out: *mut *mut c_char) -> i32;
    fn gtc_free(p: *mut c_char);
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error { Abi, InvalidInput, Overflow, Native(i32) }

pub fn valuation(x: i64, p: u32) -> Result<i64, Error> {
    if unsafe { gtc_abi_version() } != 10 { return Err(Error::Abi); }
    let input = CString::new(x.to_string()).map_err(|_| Error::InvalidInput)?;
    let mut out = 0i64;
    let status = unsafe { gtc_valuation(input.as_ptr(), p, &mut out) };
    if status == 0 { Ok(out) } else { Err(Error::Native(status)) }
}

/// Borrow input slices directly; return exact native decimal results.
pub fn native_dot(a: &[i64], b: &[i64]) -> Result<String, Error> {
    if unsafe { gtc_abi_version() } != 10 { return Err(Error::Abi); }
    if a.len() != b.len() || a.is_empty() || a.len() > 100_000 {
        return Err(Error::InvalidInput);
    }
    struct Output(*mut c_char);
    impl Drop for Output {
        fn drop(&mut self) { unsafe { gtc_free(self.0) }; }
    }
    let mut out = Output(std::ptr::null_mut());
    let status = unsafe { gtc_dot_i64_batch(a.as_ptr(), b.as_ptr(), 1, a.len(), a.len() as u64, &mut out.0) };
    if status != 0 { return Err(Error::Native(status)); }
    if out.0.is_null() { return Err(Error::InvalidInput); }
    let value = unsafe { CStr::from_ptr(out.0) }.to_str().map_err(|_| Error::InvalidInput)?;
    Ok(value.trim_end().to_owned())
}

/// Checked i64 input / i128 accumulation. Never silently wraps.
pub fn checked_dot(a: &[i64], b: &[i64]) -> Result<i128, Error> {
    if a.len() != b.len() || a.is_empty() || a.len() > 100_000 {
        return Err(Error::InvalidInput);
    }
    a.iter().zip(b).try_fold(0i128, |acc, (&x, &y)| {
        acc.checked_add(i128::from(x) * i128::from(y)).ok_or(Error::Overflow)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_abi_smoke() {
        assert_eq!(valuation(72, 2), Ok(3));
        assert_eq!(valuation(72, 3), Ok(2));
        assert!(valuation(0, 2).is_err());
        assert!(valuation(72, 4).is_err());
    }
    #[test]
    fn checked_arithmetic() {
        assert_eq!(checked_dot(&[1, 2], &[3, 4]), Ok(11));
        assert_eq!(native_dot(&[1,2], &[3,4]), Ok("11".into()));
        assert_eq!(native_dot(&[i64::MIN;2], &[i64::MIN;2]), Ok("170141183460469231731687303715884105728".into()));
        assert_eq!(checked_dot(&[i64::MIN; 2], &[i64::MIN; 2]), Err(Error::Overflow));
        assert_eq!(checked_dot(&[], &[]), Err(Error::InvalidInput));
    }
}
