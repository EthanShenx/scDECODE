# Rust correlation reconstruction

Install scDECODE and the Rust toolchain specified in [rust-toolchain.toml](rust-toolchain.toml). From the repository root, run the installer with the Python interpreter you use for scDECODE.

```sh
python scripts/install-rust-accelerator.py
```

The installer builds with [Cargo.lock](Cargo.lock) and puts the extension in the installed package for that interpreter. The extension uses the NumPy numerical kernels available in that environment. Set `FAST_ANYTHING_DISABLE=1` before starting Python to use the Python implementation for comparisons.
