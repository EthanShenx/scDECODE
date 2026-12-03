"""Locate the optional R runtime without platform-specific assumptions."""

import os
import shutil
from pathlib import Path


SYSTEM_R = "Rscript"


def rscript_command(executable: str | Path | None = None) -> str:
    return os.fspath(executable) if executable is not None else os.environ.get("SCDECODE_RSCRIPT") or SYSTEM_R


def find_rscript(executable: str | Path | None = None) -> str | None:
    return shutil.which(rscript_command(executable))
