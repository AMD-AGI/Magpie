#!/usr/bin/env bash

if [[ -f "$(dirname -- "${BASH_SOURCE[0]}")/benchmark_lib.sh" ]]; then
  source "$(dirname -- "${BASH_SOURCE[0]}")/benchmark_lib.sh"
else
  check_env_vars() {
    local name missing=()
    for name in "$@"; do
      [[ -n "${!name}" ]] || missing+=("$name")
    done
    if (( ${#missing[@]} )); then
      echo "ERROR: missing required environment variables: ${missing[*]}" >&2
      exit 1
    fi
  }

  wait_for_server_ready() {
    local port="" pid="" log="" root
    while (( $# )); do
      case "$1" in
        --port) port="$2"; shift 2 ;;
        --server-pid) pid="$2"; shift 2 ;;
        --server-log) log="$2"; shift 2 ;;
        *) echo "ERROR: unsupported readiness option: $1" >&2; return 2 ;;
      esac
    done
    [[ -n "$port" ]] || return 2
    root="$(magpie_inferencex_project_root)" || return $?
    local args=(--url "http://127.0.0.1:$port/health")
    [[ -z "$pid" ]] || args+=(--pid "$pid")
    [[ -z "$log" ]] || args+=(--log "$log")
    PYTHONPATH="$root" python3 -m infx.bench wait "${args[@]}" || exit $?
  }

  run_benchmark_serving() {
    python3 "$(dirname -- "${BASH_SOURCE[0]}")/inferencex_client.py" "$@"
  }

  run_eval() {
    local port root py
    port="$(magpie_eval_port_from_args "$@")" || return $?
    root="$(magpie_inferencex_project_root)" || return $?
    py="$(magpie_infx_client_python "$root")" || return $?
    IS_MULTINODE=false EVAL_ONLY="${EVAL_ONLY:-false}" OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}" \
    PYTHONPATH="$root" "$py" -m infx.bench eval \
      --endpoint "http://127.0.0.1:$port" \
      --concurrency "${EVAL_CONCURRENT_REQUESTS:-$CONC}" \
      --stage-to "${EVAL_RESULT_DIR:?}" --framework lm-eval
  }
fi

# Pass the counter prefix to the engine only, preserving argument boundaries.
MAGPIE_ENGINE_PREFIX=()
if [[ -n "${MAGPIE_COUNTER_DIR:-}" ]]; then
  [[ "${MAGPIE_COUNTER_ARGC:-}" =~ ^[1-9][0-9]*$ ]] || exit 2
  for ((prefix_index=0; prefix_index<MAGPIE_COUNTER_ARGC; prefix_index++)); do
    prefix_name="MAGPIE_COUNTER_ARG_$prefix_index"
    MAGPIE_ENGINE_PREFIX+=("${!prefix_name?}")
    unset "$prefix_name"
  done
  unset MAGPIE_COUNTER_ARGC prefix_index prefix_name
fi

# Server-only environment. The MAGPIE_SERVER_ENV_ and MAGPIE_SERVER_UNSET_
# prefixes are reserved for it:
#   MAGPIE_SERVER_ENV_<NAME>=<value>  the server gets NAME=<value>
#   MAGPIE_SERVER_UNSET_<NAME>=1      the server does not inherit NAME
# A variable named by both is set. Start the server with
#   env "${MAGPIE_SERVER_ENV[@]}" <server command>
# and never add a second env prefix: it would replace values such as PYTHONPATH
# rather than add to them. To add entries, set more MAGPIE_SERVER_ENV_<NAME>
# variables, or call magpie_server_env_prepend for path lists, then call
# magpie_server_env before starting the server.
magpie_server_env() {
  local name
  MAGPIE_SERVER_ENV=()
  for name in ${!MAGPIE_SERVER_UNSET_@}; do
    MAGPIE_SERVER_ENV+=(-u "${name#MAGPIE_SERVER_UNSET_}")
  done
  for name in ${!MAGPIE_SERVER_ENV_@}; do
    MAGPIE_SERVER_ENV+=("${name#MAGPIE_SERVER_ENV_}=${!name}")
  done
  MAGPIE_SERVER_ENV+=("${MAGPIE_ENGINE_PREFIX[@]}")
}

# magpie_server_env_prepend NAME VALUE: put VALUE in front of the server's
# colon-separated NAME (Magpie's value if it set one, else the inherited one).
magpie_server_env_prepend() {
  local name="$1" value="$2" variable="MAGPIE_SERVER_ENV_$1" current
  if [[ ! "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ || -z "$value" ]]; then
    echo "ERROR: usage: magpie_server_env_prepend NAME VALUE" >&2
    return 2
  fi
  if [[ -v "$variable" ]]; then
    current="${!variable}"
  elif [[ ! -v "MAGPIE_SERVER_UNSET_$name" ]]; then
    current="${!name-}"
  fi
  printf -v "$variable" '%s' "$value${current:+:$current}"
  magpie_server_env
}

magpie_server_env
