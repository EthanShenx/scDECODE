"""Compile and install the optional Rust accelerator for this Python interpreter."""

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MODULE = "fa_scdecode_core_gft_to_correlation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cargo", default="cargo", help="Cargo executable, found on PATH by default")
    parser.add_argument("--target-dir", type=Path, help="Cargo build directory")
    args = parser.parse_args()

    package = find_spec("scdecode")
    if package is None or package.origin is None:
        parser.error("Install scDECODE with this Python interpreter first.")
    cargo = shutil.which(args.cargo)
    if cargo is None:
        parser.error("Cargo is unavailable. Install the pinned Rust toolchain from rust/gft_to_correlation/rust-toolchain.toml.")
    crate = Path(__file__).resolve().parents[1] / "rust" / "gft_to_correlation"
    target = (args.target_dir or (crate / "target")).resolve()
    if sys.platform == "win32":
        library, extension = f"{MODULE}.dll", f"{MODULE}.pyd"
    elif sys.platform == "darwin":
        library, extension = f"lib{MODULE}.dylib", f"{MODULE}.so"
    elif sys.platform.startswith("linux"):
        library, extension = f"lib{MODULE}.so", f"{MODULE}.so"
    else:
        parser.error(f"The optional Rust accelerator is unavailable on {sys.platform}.")

    environment = {**os.environ, "PYO3_PYTHON": sys.executable}
    subprocess.run([cargo, "build", "--release", "--locked", "--target-dir", str(target)],
                   cwd=crate, env=environment, check=True)
    destination = Path(package.origin).parent / extension
    with TemporaryDirectory(prefix=".scdecode-rust-", dir=destination.parent) as staging:
        candidate = Path(staging) / extension
        shutil.copy2(target / "release" / library, candidate)
        check_import = (
            "import importlib.util, sys; "
            "spec = importlib.util.spec_from_file_location(sys.argv[1], sys.argv[2]); "
            "module = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(module); "
            "assert callable(module.gft_to_correlation)"
        )
        subprocess.run([sys.executable, "-c", check_import, MODULE, str(candidate)], check=True)
        candidate.replace(destination)
    print(f"Installed the Rust accelerator in {destination}")


if __name__ == "__main__":
    main()
