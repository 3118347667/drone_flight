#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
export LC_ALL=C.UTF-8
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export PATH="$PWD/../virtualenvs/env_drone_flight/bin:$PATH"
unset DISPLAY
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec ../virtualenvs/env_drone_flight/bin/python flight.py --help
    fi
done
if [[ "${FLIGHT_ROS:-0}" == 1 ]]; then
    set +u
    source /opt/ros/humble/setup.bash
    set -u
fi
busy=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$busy" ]]; then
    echo "GPU 0 already has compute processes: $busy" >&2
    exit 2
fi
kit="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/validate/p2p/enabled=false --/validate/p2p/memoryCheck/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/renderer/activeGpu=0"
out=""
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--out" ]]; then out="$arg"; fi
    if [[ "$arg" == --out=* ]]; then out="${arg#--out=}"; fi
    prev="$arg"
done
../virtualenvs/env_drone_flight/bin/python -u flight.py "$@" --headless --device cuda:0 --kit_args "$kit"
# Kit's fast shutdown can exit with status zero while Python unwinds an exception.
if [[ -n "$out" && -f "$out/error.log" ]]; then
    echo "Flight run failed. See $out/error.log" >&2
    exit 1
fi
