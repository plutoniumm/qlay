#!/usr/bin/env bash
# ./do develop | check | lint [--fix] | test | docs | pages | build
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -x .venv/bin/python ] && export PATH="$PWD/.venv/bin:$PATH"
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
py=$(git ls-files 'qlay/*.py' 'tests/*.py' 'bench/*.py' setup.py)

case "${1:-}" in
  develop) python setup.py -q build_ext --inplace ;; # optimised, checks on. Never benchmark it
  check) cargo check --workspace --all-targets ;;
  lint)
    if [ "${2:-}" = --fix ]; then cargo fmt --all && python -m black -q -l 120 $py; fi
    cargo fmt --all --check
    cargo clippy -q --workspace --all-targets -- -D warnings
    python -m black -q -l 120 --check $py
    ;;
  test)
    cargo test --workspace --exclude qlay-py
    "$0" develop
    python -m unittest discover -s tests -t .
    ;;
  docs) tools/docs/build ;;
  pages) # the docs site onto the branch gh-pages, which GitHub Pages serves
    tools/docs/build
    d=$(mktemp -d) && cp -R docs/.vitepress/dist/. "$d" && touch "$d/.nojekyll"
    git -C "$d" init -q -b gh-pages && git -C "$d" add -A && git -C "$d" commit -qm "docs of $(git rev-parse --short HEAD)"
    git -C "$d" push -qf "$(git remote get-url origin)" gh-pages && rm -rf "$d"
    ;;
  build) tools/build/build ;;
  *) sed -n 2p "$0" >&2 && exit 1 ;;
esac
