#!/bin/bash
# Start a command with the paths to Aphros set (see aphros.sh).
export APHROS="${APHROS_HOME:-$HOME/aphros}/ap.mfer" APHROS_BASE="${APHROS_HOME:-$HOME/aphros}/sim_base.conf"
[ -x "$APHROS" ] || { echo "Aphros not found: run envs/aphros.sh, or set APHROS_HOME"; exit 1; }
exec "$@"
