#!/bin/bash
# Allow running as root (UE4 restriction)
export UE4_ROOT=""
# Must set CARLA_ROOT
export CARLA_ROOT=/home/tmp2/carla
export CARLA_SERVER=${CARLA_ROOT}/CarlaUE4.sh
export PYTHONPATH=${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg:${PYTHONPATH}
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
# Keep the CARLA egg first so `import carla` resolves to libcarla instead of the source tree.
B2D_ROOT=/home/tmp2/Bench2Drive
export PYTHONPATH=$PYTHONPATH:${B2D_ROOT}/leaderboard
export PYTHONPATH=$PYTHONPATH:${B2D_ROOT}/leaderboard/team_code
export PYTHONPATH=$PYTHONPATH:${B2D_ROOT}/scenario_runner
export SCENARIO_RUNNER_ROOT=${B2D_ROOT}/scenario_runner

export LEADERBOARD_ROOT=${B2D_ROOT}/leaderboard
export CHALLENGE_TRACK_CODENAME=SENSORS
export PORT=$1
export TM_PORT=$2
export DEBUG_CHALLENGE=0
export REPETITIONS=1 # multiple evaluation runs
export RESUME=True
export IS_BENCH2DRIVE=$3
export PLANNER_TYPE=$9
export GPU_RANK=${10}

# TCP evaluation
export ROUTES=$4
export TEAM_AGENT=$5
export TEAM_CONFIG=$6
export CHECKPOINT_ENDPOINT=$7
export SAVE_PATH=$8
mkdir -p "${SAVE_PATH}"

CUDA_VISIBLE_DEVICES=${GPU_RANK} python3 -X faulthandler ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py \
--routes=${ROUTES} \
--repetitions=${REPETITIONS} \
--track=${CHALLENGE_TRACK_CODENAME} \
--checkpoint=${CHECKPOINT_ENDPOINT} \
--agent=${TEAM_AGENT} \
--agent-config=${TEAM_CONFIG} \
--debug=${DEBUG_CHALLENGE} \
--record=${RECORD_PATH} \
--resume=${RESUME} \
--port=${PORT} \
--traffic-manager-port=${TM_PORT} \
--gpu-rank=${GPU_RANK} \
