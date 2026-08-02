#!/usr/bin/env bash
# submit.sh — thin wrapper around the self-contained sco_submit_pi.sh, which
# targets rldev (idle, CPU-only spec, no GPU contention) by default. Tengshiyuan's
# files are untouched.
#
#   ./submit.sh flood-smoke.conf            # DRY-RUN (prints the sco command)
#   ./submit.sh flood-smoke.conf --submit   # launch (2 nodes, 2k sandboxes)
#   ./submit.sh flood-8k.conf --submit      # 8 nodes, 8k sandboxes
#   ./submit.sh flood.conf --submit         # the 100k (10w) run
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF="${1:?usage: submit.sh <conf> [--submit]}"
[ -f "$CONF" ] || CONF="$HERE/$CONF"
[ -f "$CONF" ] || { echo "conf not found: $1"; exit 1; }
ACTION="${2:-}"
exec bash "$HERE/sco_submit_pi.sh" "$CONF" "$ACTION"
