#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

installer=$(dirname "$0")/../install.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/uname" <<'EOF'
#!/bin/sh
case "$1" in -s) echo Linux ;; -m) echo x86_64 ;; *) exit 1 ;; esac
EOF
cat > "$tmp/curl" <<'EOF'
#!/bin/sh
case "$1" in
    -s) [ "$2" = "https://api.github.com/repos/$expected_repo/releases/tags/$SHAI_RELEASE" ] || exit 1
        printf '{"assets":[{"browser_download_url":"%s"}]}\n' "$asset_url" ;;
    -L) [ "$4" = "$asset_url" ] || exit 1
        exit 73 ;; # Matched the download request; stop before writing any binary.
    *) exit 1 ;;
esac
EOF
chmod +x "$tmp/uname" "$tmp/curl"

check() (
    export SHAI_RELEASE="$1" expected_repo="${2:-ovh/shai}"
    unset SHAI_REPO
    if [ -n "$2" ]; then export SHAI_REPO="$2"; fi
    export asset_url="https://github.com/$expected_repo/releases/download/$1/$3"
    status=0
    HOME="$tmp" PATH="$tmp:$PATH" sh "$installer" --install-dir "$tmp" > "$tmp/log" 2>&1 || status=$?
    if [ "$status" -ne 73 ]; then
        cat "$tmp/log" >&2
        printf 'FAIL: %s: expected %s\n' "$1" "$asset_url" >&2
        exit 1
    fi
    printf 'PASS %s %s -> %s\n' "$expected_repo" "$1" "$3"
)

check v0.2.2 '' shai-linux-x86_64
check v0.2.2-shaiss.1 shaiss/shai shai-linux-x86_64
# A malformed version is still a named tag; it must not select the untagged asset.
check v0.2.2-shaiss.x shaiss/shai shai-v0.2.2-shaiss.x-linux-x86_64
# A named release tag keeps the tag in the asset name.
check unstable '' shai-unstable-linux-x86_64
# A partial version is a named tag under the stricter version check.
check v0.2 '' shai-v0.2-linux-x86_64
