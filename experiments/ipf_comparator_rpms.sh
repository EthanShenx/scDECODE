#!/usr/bin/env bash
# Stage native dependencies from the cluster's matching CentOS installation media.
set -eu -o pipefail
[[ $# -ge 2 ]] || { echo 'Usage: bash ipf_comparator_rpms.sh ROOT PACKAGE ...' >&2; exit 2; }
root=$(cd -- "$1" && pwd -P)
shift
remote=false
if [[ ${1:-} == --centos79 ]]; then remote=true; shift; fi
system="$root/runtime/native-system"
mkdir -p "$system/sysroot" "$system/rpms" "$system/pkgconfig" "$system/rpmdb" "$system/gnupg"
chmod 700 "$system/gnupg"
exec 8>"$system/.rpm-stage.lock"
flock 8
key=/mnt/cdrom/RPM-GPG-KEY-CentOS-7
fingerprint=6341AB2753D78A78A7C27BB124C6A8A7F4A80EB5
gpg --homedir "$system/gnupg" --batch --quiet --import "$key"
gpg --homedir "$system/gnupg" --with-colons --fingerprint "$fingerprint" |
    awk -F: -v f="$fingerprint" '$1=="fpr" && $10==f {ok=1} END {exit !ok}'
rpm --dbpath "$system/rpmdb" --initdb
rpm --dbpath "$system/rpmdb" --import "$key"
mirror=https://mirrors.nju.edu.cn/centos-vault/7.9.2009/os/x86_64/Packages
if $remote && [[ ! -s $system/rpms/centos79-index.html ]]; then
    curl -fLsS --retry 3 --max-time 180 "$mirror/" -o "$system/rpms/centos79-index.tmp"
    mv "$system/rpms/centos79-index.tmp" "$system/rpms/centos79-index.html"
fi
for name in "$@"; do
    [[ $name =~ ^[A-Za-z0-9.+_-]+$ ]] || exit 2
    if $remote; then
        mapfile -t names < <(awk -F'"' -v p="$name" '{for(i=2;i<=NF;i+=2) if(index($i,p"-")==1 &&
            substr($i,length(p)+2,1) ~ /[0-9]/ && $i ~ /\.(x86_64|noarch)\.rpm$/) print $i}' \
            "$system/rpms/centos79-index.html" | sort -u)
        [[ ${#names[@]} == 1 ]] || { echo "No unique CentOS 7.9 RPM for $name" >&2; exit 1; }
        rpm_file="$system/rpms/${names[0]}"
        if [[ ! -f $rpm_file ]]; then
            curl -fLsS --retry 3 --max-time 180 "$mirror/${names[0]}" -o "$rpm_file.tmp"
            mv "$rpm_file.tmp" "$rpm_file"
        fi
    else
        candidates=(/mnt/cdrom/Packages/"$name"-[0-9]*.x86_64.rpm)
        [[ -f ${candidates[0]} ]] || candidates=(/mnt/cdrom/Packages/"$name"-[0-9]*.noarch.rpm)
        [[ ${#candidates[@]} -eq 1 && -f ${candidates[0]} ]] || { echo "No unique native RPM for $name" >&2; exit 1; }
        rpm_file=${candidates[0]}
    fi
    [[ $(rpm --dbpath "$system/rpmdb" -qp --queryformat '%{NAME}' "$rpm_file") == "$name" ]]
    rpm --dbpath "$system/rpmdb" -K "$rpm_file"
    (cd "$system/sysroot"; rpm2cpio "$rpm_file" | cpio -idmu --quiet --no-absolute-filenames)
    sha256sum "$rpm_file" > "$system/rpms/$name.sha256"
done
for pc in "$system/sysroot/usr/lib64/pkgconfig/"*.pc "$system/sysroot/usr/share/pkgconfig/"*.pc; do
    [[ -f $pc ]] || continue
    sed -E "s|^([[:alnum:]_]+)=/usr(/.*)?$|\1=$system/sysroot/usr\2|" "$pc" >"$system/pkgconfig/${pc##*/}"
done
