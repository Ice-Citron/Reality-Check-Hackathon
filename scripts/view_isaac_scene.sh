#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
scene="$root/output/isaac-bolt-to-tray"
if [[ ! -s "$scene/frames/bolt-to-tray.usdc" ]]; then
    uv run --script "$root/scripts/export_isaac_preview.py"
fi
export DISPLAY=${DISPLAY:-:0}
auth_dir=$(mktemp -d)
trap 'rm -f "$auth_dir/Xauthority"; rmdir "$auth_dir"' EXIT
touch "$auth_dir/Xauthority"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_dir/Xauthority" nmerge -
if [[ ! -s "$auth_dir/Xauthority" ]]; then
    echo "No X11 cookie for $DISPLAY" >&2
    exit 1
fi
chmod 444 "$auth_dir/Xauthority"
docker run --rm --name reality-check-isaac-preview --gpus all \
    -e DISPLAY -e XAUTHORITY=/tmp/rc-auth -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e ACCEPT_EULA=Y -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$auth_dir/Xauthority:/tmp/rc-auth:ro" -v "$scene:/preview:ro" \
    -v "$root/scripts/isaac_scene_viewer.py:/viewer.py:ro" \
    --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.2.0 /viewer.py
