#!/usr/bin/env bash
set -eo pipefail

if (( $# < 1 || $# > 4 )); then
    printf 'Usage: bash %s UNITREE_ROS2_SOURCE [ROS_SETUP [WORKSPACE [PYTHON]]]\n' "$0" >&2
    exit 2
fi

packages="$1/cyclonedds_ws/src/unitree"
ros_setup=${2:-/opt/ros/foxy/setup.bash}
workspace=${3:-"$HOME/.cache/navgpt-go2-control"}
python=${4:-/usr/bin/python3}

for file in "$ros_setup" "$packages/unitree_api/package.xml" "$packages/unitree_go/package.xml"; do
    if [[ ! -r "$file" ]]; then
        printf 'Cannot read %s\n' "$file" >&2
        exit 2
    fi
done

# Source the same underlay used by the onboard SSH control session.
source "$ros_setup"
if ! command -v colcon >/dev/null; then
    printf 'colcon is required to build the Go2 ROS 2 interfaces.\n' >&2
    exit 2
fi
"$python" -c 'import rclpy'

colcon --log-base "$workspace/log" build \
    --base-paths "$packages/unitree_api" "$packages/unitree_go" \
    --packages-select unitree_api unitree_go \
    --build-base "$workspace/build" --install-base "$workspace/install" \
    --cmake-args -DBUILD_TESTING=OFF "-DPYTHON_EXECUTABLE=$python" "-DPython3_EXECUTABLE=$python"

source "$workspace/install/local_setup.bash"
"$python" - <<'PY'
from rclpy.type_support import check_for_type_support
from unitree_api.msg import Request, Response
from unitree_go.msg import WirelessController

for message_type in (Request, Response, WirelessController):
    check_for_type_support(message_type)
    message_type()
PY
printf 'Verified Go2 message type support. SSH overlay: %s/install/local_setup.sh\n' "$workspace"
