#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p outputs
checkout() {
    local url=$1 revision=$2 target=$3
    if [[ -e outputs/$target ]]; then
        [[ -r "outputs/$target/.source-commit" && "$(cat "outputs/$target/.source-commit")" == "$revision" ]] ||
          { echo "Check existing outputs/$target before proceeding." >&2; exit 1; }
        return
    fi
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/outputs:/out" -w /out \
        --entrypoint /bin/sh alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
        -euc 'work=$(mktemp -d /out/incoming.XXXXXXXX)
            cd "$work"
            git init -q
            git fetch -q --depth 1 "$1" "$2"
            git checkout --detach -q FETCH_HEAD
            test "$(git rev-parse HEAD)" = "$2"
            git rev-parse HEAD > .source-commit
            rm -rf .git
            cd /out
            mv "$work" "$3"' get "$url" "$revision" "$target"
}
checkout https://github.com/Aerial-Manipulation-Lab/MARL_cooperative_aerial_manipulation_ext.git 8fd1868e1b28080aa9d6d93fc12b8ceec130cda6 upstream
checkout https://github.com/jackzeng-robotics/skrl.git 9312964e41f7a2b6c9a086bd59470ef52d2b1a07 skrl
