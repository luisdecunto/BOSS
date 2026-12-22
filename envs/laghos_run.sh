#!/bin/bash
# Start a command with the path to Laghos set (see laghos.sh).
export LAGHOS="${LAGHOS_HOME:-$HOME/laghos}/src/laghos"
[ -x "$LAGHOS" ] || { echo "Laghos not found: run envs/laghos.sh, or set LAGHOS_HOME"; exit 1; }
exec "$@"
