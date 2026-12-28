fn main() {
    // Limit extension linking to the cdylib. Proc macros must remain ordinary
    // host libraries. Chained fixups avoid a misaligned LINKEDIT pool on Apple ld 27037.
    if cfg!(feature = "python") && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-fixup_chains");
    }
}
