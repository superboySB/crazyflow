#!/usr/bin/env bash
# Helpers for the optional offline identification commands.
CF_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CF_OUTPUTS=$(realpath -m "$CF_ROOT/outputs")
cf_die() { printf '%s\n' "$*" >&2; exit 1; }
cf_runtime() { mkdir -p "$CF_OUTPUTS"; }
cf_container_cpu() { GPU=cpu "$CF_ROOT/gap" "$@"; }
cf_to_container() {
  local path
  path=$(realpath -m "$1")
  case "$path" in
    "$CF_OUTPUTS"|"$CF_OUTPUTS"/*) printf '/outputs%s\n' "${path#"$CF_OUTPUTS"}" ;;
    *) cf_die '请选择 outputs 下的路径' ;;
  esac
}
