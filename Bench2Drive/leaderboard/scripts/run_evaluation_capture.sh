#!/bin/bash
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
B2D_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_PORT=30000
BASE_TM_PORT=50000
IS_BENCH2DRIVE=True
BASE_ROUTES=${B2D_ROOT}/leaderboard/data/bench2drive220

# Use capture version of agent
TEAM_AGENT=${B2D_ROOT}/Bench2DriveZoo/team_code/vad_b2d_agent_capture.py

TEAM_CONFIG=${B2D_ROOT}/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py+/home/tmp2/vad_b2d_base.pth
BASE_CHECKPOINT_ENDPOINT=eval_capture
SAVE_PATH=${B2D_ROOT}/eval_capture/
PLANNER_TYPE=only_traj

# Create capture directory
mkdir -p ./agent_comparison/vad_agent

echo "=========================================="
echo "Running Evaluation with Data Capture"
echo "=========================================="
echo "Agent: $TEAM_AGENT"
echo "Capture dir: ./agent_comparison/vad_agent"
echo ""

GPU_RANK=0
PORT=$BASE_PORT
TM_PORT=$BASE_TM_PORT
ROUTES="${BASE_ROUTES}.xml"
CHECKPOINT_ENDPOINT="${BASE_CHECKPOINT_ENDPOINT}.json"
bash "$SCRIPT_DIR/run_evaluation.sh" $PORT $TM_PORT $IS_BENCH2DRIVE $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK
