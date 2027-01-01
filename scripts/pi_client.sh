#!/bin/bash
# The client of one household on a Raspberry Pi, see docs/installation.md:
#   bash pi_client.sh <address of the PC> <household>
cd "$(dirname "$0")" && source venv/bin/activate || exit 1
[ -f "$2.npz" ] || { echo "there is no file $2.npz in $PWD"; exit 1; }
export FLWR_TELEMETRY_ENABLED=0 FLWR_DISABLE_UPDATE_CHECK=1
while true; do                     # the client stops by itself when the server restarts: start it again
    flower-supernode --insecure --superlink "$1:8000" --node-config "data-file='$PWD/$2.npz' local-folder='$PWD/out/$2'"
    echo "no connection with the server at $1: trying again in 5 seconds (stop with Ctrl-C twice)"
    sleep 5
done
