#!/usr/bin/env bash
# Point an already extracted, verified Posit RPM at its private benchmark prefix.
set -euo pipefail
[[ $# -eq 1 ]] || { echo "Usage: bash ipf_r_runtime.sh ROOT" >&2; exit 2; }
root=$(cd -- "$1" && pwd -P)
runtime="$root/runtime"
baked=/opt/R/4.4.0
prefix="$runtime/posit-r44$baked"
rhome="$prefix/lib/R"
library="$runtime/R-library"
die() { echo "R runtime: $*" >&2; exit 1; }
[[ -x $rhome/bin/exec/R && -x $prefix/bin/Rscript && -f $rhome/etc/Makeconf ]] ||
    die "missing extracted Posit R 4.4.0 under $prefix"
[[ $(readlink -f -- "$prefix") == "$prefix" ]] ||
    die "expected a private extraction at $prefix"
# R's installed shell scripts and Makeconf contain unquoted build prefixes.
[[ $prefix != *[!a-zA-Z0-9_./+-]* ]] ||
    die "the extracted build prefix contains characters unsupported by its installed launch scripts"
mkdir -p -- "$runtime/bin" "$library"
exec 9>"$runtime/.r44-setup.lock"
flock 9
scratch=$(mktemp -d -- "$runtime/.r44-setup.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

for candidate in "$prefix/bin/R" "$rhome/bin/"* "$rhome/etc/Makeconf" "$rhome/etc/ldpaths"; do
    [[ -f $candidate ]] || continue
    case "$candidate" in
        "$rhome/etc/Makeconf"|"$rhome/etc/ldpaths"|"$prefix/bin/R"|"$rhome/bin/R") ;;
        *) [[ $(head -c2 -- "$candidate") == '#!' ]] || continue ;;
    esac
    target=$(readlink -f -- "$candidate")
    [[ $target == "$prefix/"* ]] || die "installed script resolves outside private extraction: $candidate"
    LC_ALL=C grep -IqF -- "$baked" "$target" || continue
    # The relocated prefix ends in the original prefix. Protect full, already
    # relocated occurrences so a rerun cannot prepend the runtime path again.
    IPF_BAKED="$baked" IPF_ACTUAL="$prefix" /usr/bin/perl -0777 -pe '
        my ($old, $new) = @ENV{qw(IPF_BAKED IPF_ACTUAL)};
        my @parts = split(/\Q$new\E/, $_, -1);
        for (@parts) { s/\Q$old\E(?![A-Za-z0-9_.-])/$new/g; }
        $_ = join($new, @parts);
    ' "$target" >"$scratch/relocated"
    if ! cmp -s -- "$target" "$scratch/relocated"; then
        chmod --reference="$target" -- "$scratch/relocated"
        mv -fT -- "$scratch/relocated" "$target"
        echo "Relocated $target"
    fi
done

cat >"$scratch/Rscript" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
prefix="$runtime/posit-r44/opt/R/4.4.0"
export R_HOME="$prefix/lib/R" RHOME="$prefix/lib/R"
export R_LIBS_USER="$runtime/R-library" R_LIBS_SITE=NULL
export R_ENVIRON=/dev/null R_ENVIRON_USER=/dev/null R_PROFILE=/dev/null R_PROFILE_USER=/dev/null
export PATH="$runtime/bin:$prefix/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export LD_LIBRARY_PATH="$R_HOME/lib"
if [[ -d $runtime/native-system/lib ]]; then
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$runtime/native-system/opt/lib:$runtime/native-system/opt/lib64:$runtime/native-system/lib:$runtime/native-system/sysroot/usr/lib64"
fi
if [[ -f $runtime/native-system/Makevars ]]; then
    export R_MAKEVARS_USER="$runtime/native-system/Makevars"
fi
unset R_LIBS R_ARCH R_SHARE_DIR R_INCLUDE_DIR R_DOC_DIR LD_PRELOAD
exec "$prefix/bin/Rscript" "$@"
WRAPPER
chmod 755 -- "$scratch/Rscript"
wrapper="$runtime/bin/Rscript"
"$scratch/Rscript" --vanilla -e '
    args <- commandArgs(trailingOnly = TRUE)
    expected <- normalizePath(args[[1L]], mustWork = TRUE)
    private <- normalizePath(args[[2L]], mustWork = TRUE)
    observed <- normalizePath(.libPaths(), mustWork = TRUE)
    stopifnot(identical(as.character(getRversion()), "4.4.0"),
              identical(normalizePath(R.home()), expected),
              identical(normalizePath(Sys.getenv("R_LIBS_USER")), private),
              identical(observed[[1L]], private),
              all(observed == private | startsWith(observed, paste0(expected, "/"))))
    cat("R", as.character(getRversion()), "\nR home", expected, "\nPrivate user library", private, "\n")
    required <- c(CAMO="1.0", singIST="0.99.62")
    for (pkg in names(required)) {
        if (!requireNamespace(pkg, quietly=TRUE)) {
            cat(pkg, required[[pkg]], "pending: package or dependency unavailable\n")
        } else {
            version <- as.character(utils::packageVersion(pkg))
            status <- if (identical(version, required[[pkg]])) "version matched" else "pending: version mismatch"
            cat(pkg, version, status, "\n")
        }
    }
' "$rhome" "$library"
if [[ ! -x $wrapper || -L $wrapper ]] || ! cmp -s -- "$scratch/Rscript" "$wrapper"; then
    mv -fT -- "$scratch/Rscript" "$wrapper"
fi
echo "Rscript $wrapper"
