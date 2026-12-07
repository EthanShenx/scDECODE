"""Install the downloaded CentOS 7 packages with the standalone Posit R executable."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from ipf_comparator_install import dcf, fetch_package, write


def compiler(runtime):
    external = runtime / "native-system"
    libs = external / "lib"
    libs.mkdir(exist_ok=True, parents=True)
    gcc = Path("/gpfsdata/apps/gcc-12.1.0")
    fort = Path("/gpfsdata/apps/gcc-8.2.0")
    for source, names in ((gcc, ("libstdc++.so.6", "libgcc_s.so.1", "libgomp.so.1")),
                          (fort, ("libgfortran.so.5", "libquadmath.so.0"))):
        for name in names:
            destination = libs / name
            origin = source / "lib64" / name
            if not destination.exists() and origin.exists():
                destination.symlink_to(origin.resolve())
    makevars = external / "Makevars"
    sysroot = external / "sysroot/usr"
    extra = external / "opt"
    lines = [f"CC = {gcc}/bin/gcc", f"FC = {fort}/bin/gfortran", f"F77 = {fort}/bin/gfortran",
             f"FLIBS = -L{fort}/lib64 -lgfortran -lquadmath -lm",
             f"LDFLAGS += -L{extra}/lib -L{sysroot}/lib64 -L{fort}/lib64",
             f"CPPFLAGS += -I{extra}/include -I{sysroot}/include"]
    for name in ("CXX", "CXX11", "CXX14", "CXX17", "CXX20"):
        lines.append(f"{name} = {gcc}/bin/g++")
        lines.append(f"{name}PICFLAGS = -fPIC")
        lines.append(f"{name}FLAGS = -O2 -g0")
        if name != "CXX":
            lines.append(f"{name}STD = -std=gnu++{name[3:]}")
    makevars.write_text("\n".join(lines) + "\n")
    home = runtime / "posit-r44/opt/R/4.4.0/lib/R"
    environment = dict(os.environ)
    for name in ("R_LIBS", "LD_PRELOAD", "R_ARCH", "R_SHARE_DIR", "R_INCLUDE_DIR", "R_DOC_DIR"):
        environment.pop(name, None)
    environment.update(PATH=f"{home}/bin:{gcc}/bin:{fort}/bin:/gpfsdata/apps/cmake-3.31.5/bin:/usr/bin:/bin",
                       R_HOME=str(home), RHOME=str(home), R_LIBS_USER=str(runtime / "R-library"),
                       R_LIBS_SITE="NULL", R_ENVIRON="/dev/null", R_ENVIRON_USER="/dev/null",
                       R_PROFILE="/dev/null", R_PROFILE_USER="/dev/null", R_MAKEVARS_USER=str(makevars),
                       LD_LIBRARY_PATH=f"{home}/lib:{extra}/lib:{extra}/lib64:{libs}:{sysroot}/lib64",
                       LIBRARY_PATH=f"{extra}/lib:{sysroot}/lib64:{fort}/lib64",
                       CPATH=f"{extra}/include:{sysroot}/include",
                       PKG_CONFIG_PATH=f"{extra}/lib/pkgconfig:{extra}/lib64/pkgconfig:{external}/pkgconfig",
                       LC_ALL="C", MAKEFLAGS="-j1")
    return home, environment


def install(name, spec, home, env, directory, logs, library):
    if spec["origin"] != "github":
        spec = fetch_package(name, dict(spec))
    elif not spec.get("sha256"):
        raise ValueError(f"{name}: missing verified upstream archive SHA-256")
    path = Path(spec["path"])
    receipt = logs / f"{name}.json"
    description = library / name / "DESCRIPTION"
    if receipt.exists() and description.exists():
        previous = json.loads(receipt.read_text())
        existing = dcf(description.read_text(encoding="utf8", errors="replace"))[0]
        if previous.get("sha256") == spec["sha256"] and existing["Version"] == spec["version"]:
            return
    with (logs / f"{name}.log").open("w") as log:
        command = [str(home/"bin/R"), "CMD", "INSTALL", "--pkglock", "--no-multiarch", "--no-docs"]
        subprocess.run([*command, "-l", str(library), str(path)],
                       env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    installed = dcf(description.read_text(encoding="utf8", errors="replace"))[0]
    if installed["Version"] != spec["version"]:
        raise ValueError(f"{name}: installed {installed['Version']}, required {spec['version']}")
    write(receipt, {"package": name, "version": installed["Version"], "sha256": spec["sha256"],
                    "origin": spec["origin"], "commit": spec.get("commit"), "built": installed.get("Built")})


def build(root, workers):
    runtime = root / "runtime"
    directory = runtime / "comparator-sources"
    logs = runtime / "comparator-build"
    logs.mkdir(exist_ok=True)
    library = runtime/"R-library"
    home, env = compiler(runtime)
    plan = json.loads((directory/"dependency-plan.json").read_text())
    done, failed, running = set(), set(), {}
    waiting = set(plan)
    deadline = time.monotonic() + 14400
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while waiting or running:
            candidates = sorted(name for name in waiting if set(plan[name]["dependencies"]) <= done)
            for name in candidates:
                if len(running) >= workers:
                    break
                spec = plan[name]
                if not Path(spec["path"]).is_file():
                    continue
                running[pool.submit(install, name, spec, home, env, directory, logs, library)] = name
                waiting.remove(name)
            if not running:
                missing = [name for name in candidates if not Path(plan[name]["path"]).exists()]
                if missing and time.monotonic() < deadline and not (directory/"dependency-cache.json").exists():
                    time.sleep(15)
                    continue
                break
            completed, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in completed:
                name = running.pop(future)
                try:
                    future.result()
                    done.add(name)
                    print(f"{len(done)}/{len(plan)} installed {name}", flush=True)
                except Exception as exc:
                    failed.add(name)
                    print(f"FAILED {name}: {exc}", flush=True)
    write(logs/"status.json", {"installed": sorted(done), "failed": sorted(failed), "waiting": sorted(waiting)})
    if failed or waiting:
        raise SystemExit(f"Failed: {sorted(failed)}. Unresolved: {sorted(waiting)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with (args.root/"runtime/.comparator-build.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        build(args.root.resolve(), args.workers)
