#!/usr/bin/env bash
set -euo pipefail

directory=${0%/*}
if (( $# == 16 )) && [[ ${16} =~ ^[1-9][0-9]*$ ]]; then
    if "$directory/floor_audit_batch" "$@"; then
        exit 0
    fi
    printf '%s\n' 'Single-bucket traversal failed. Retrying with the reference executable.' >&2
fi
exec "$directory/floor_audit_reference" "$@"
