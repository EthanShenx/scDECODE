#!/usr/bin/env bash
# Build the native shared libraries unavailable at the required versions on CentOS 7.
set -euo pipefail
root=$(cd -- "$1" && pwd -P)
kind=$2
rt="$root/runtime"
native="$rt/native-system"
prefix="$native/opt"
src="$native/src"
mkdir -p "$prefix" "$src"
exec 9>"$native/.$kind.build.lock"
flock 9
export LC_ALL=C
export PATH=/gpfsdata/apps/cmake-3.31.5/bin:/gpfsdata/apps/gcc-12.1.0/bin:/usr/bin:/bin
export CC=/gpfsdata/apps/gcc-12.1.0/bin/gcc CXX=/gpfsdata/apps/gcc-12.1.0/bin/g++
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig:$prefix/lib64/pkgconfig:$native/pkgconfig"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib64:$native/lib:$native/sysroot/usr/lib64"
export CPPFLAGS="-I$prefix/include -I$native/sysroot/usr/include"
export LDFLAGS="-L$prefix/lib -L$native/sysroot/usr/lib64"
cd "$src"
case "$kind" in
    gmp)
        echo 'a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898  gmp-6.3.0.tar.xz' | sha256sum -c -
        mkdir -p build-gmp
        cd build-gmp
        ../gmp-6.3.0/configure --prefix="$prefix" --enable-cxx --enable-shared --disable-static
        make -j4
        make install
        ;;
    libgit2)
        commit=3f4182d15eab74a302718f2de454ffadb1995626
        sha256sum -c libgit2-1.8.4.tar.gz.sha256
        cmake -S "libgit2-$commit" -B build-git2 -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
            -DCMAKE_PREFIX_PATH="$native/sysroot/usr" -DCMAKE_C_COMPILER="$CC" -DBUILD_TESTS=OFF \
            -DBUILD_EXAMPLES=OFF -DBUILD_CLI=OFF -DUSE_SSH=OFF -DUSE_HTTPS=OpenSSL -DREGEX_BACKEND=builtin
        cmake --build build-git2 --parallel 4
        cmake --install build-git2
        ;;
    openssl)
        if [[ -f $prefix/lib/libssl.so.1.1 && -x $prefix/bin/openssl ]] &&
                "$prefix/bin/openssl" version | grep -q '^OpenSSL 1.1.1w '; then exit 0; fi
        if [[ -f openssl-1.1.1w.tar.gz ]]; then
            echo 'cf3098950cb4d853ad95c0841f1f9c6d3dc102dccfcacd521d93925208b76ac8  openssl-1.1.1w.tar.gz' | sha256sum -c -
            source_dir=openssl-1.1.1w
        else
            source_dir=openssl-e04bd3433fd84e1861bf258ea37928d9845e6a86
            sha256sum -c openssl-git.sha256
            grep -q 'OpenSSL 1.1.1w ' "$source_dir/include/openssl/opensslv.h"
        fi
        mkdir -p build-openssl
        cd build-openssl
        "../$source_dir/Configure" linux-x86_64 --prefix="$prefix" --openssldir=/etc/pki/tls shared no-tests
        make -j4
        make install_sw
        ;;
    webp)
        commit=845d5476a866141ba35ac133f856fa62f0b7445f
        sha256sum -c webp-1.4.0.sha256
        cmake -S "libwebp-$commit" -B build-webp -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
            -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF \
            -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
            -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
            -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=ON
        cmake --build build-webp --parallel 4
        cmake --install build-webp
        ;;
    *) echo "Expected gmp, libgit2, openssl or webp" >&2; exit 2 ;;
esac
