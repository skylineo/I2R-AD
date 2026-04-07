#!/bin/bash
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

BASE_PORT=30000
BASE_TM_PORT=50000
IS_BENCH2DRIVE=True

CONFIG_NAME=hipad_b2d_stage2

TEAM_AGENT=bench2drive/leaderboard/team_code/hipad_b2d_agent.py
TEAM_CONFIG=/home/tmp2/HiP-AD/projects/configs/$CONFIG_NAME.py+\
/home/tmp2/HiP-AD/hipad_stage2.pth

PLANNER_TYPE=traj
ROUTES=bench2drive/leaderboard/data/bench2drive220.xml
SAVE_PATH=evaluation/$CONFIG_NAME
CHECKPOINT_ENDPOINT=evaluation/$CONFIG_NAME/$CONFIG_NAME.json
GPU_RANK=0
PORT=${1:-$BASE_PORT}
TM_PORT=${2:-$BASE_TM_PORT}

if [ ! -d "$SAVE_PATH" ]; then
    mkdir -p "$SAVE_PATH"
fi

echo -e "REPO_ROOT: $REPO_ROOT"
echo -e "PORT: $PORT"
echo -e "TM_PORT: $TM_PORT"
echo -e "ROUTES: $ROUTES"
echo -e "CHECKPOINT_ENDPOINT: $CHECKPOINT_ENDPOINT"
echo -e "GPU_RANK: $GPU_RANK"
echo -e "bash bench2drive/leaderboard/scripts/run_evaluation.sh $PORT $TM_PORT $IS_BENCH2DRIVE $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK"
echo -e "\033[36m***********************************************************************************\033[0m"

bash -e bench2drive/leaderboard/scripts/run_evaluation.sh $PORT $TM_PORT $IS_BENCH2DRIVE $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK 2>&1 | tee ${CHECKPOINT_ENDPOINT%.json}.log
