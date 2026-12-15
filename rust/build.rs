fn main() {
    println!("cargo:rerun-if-env-changed=GTC_NATIVE_LIB_DIR");
    let dir = std::env::var("GTC_NATIVE_LIB_DIR").expect("set GTC_NATIVE_LIB_DIR to the CMake build directory");
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=axiom_gtc_native");
}
