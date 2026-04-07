#!/bin/bash
# Stable RL Training Script for Bench2Drive (No-V default)

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARLA_ROOT="/home/tmp2/carla"

# Set environment variables
export CARLA_ROOT="$CARLA_ROOT"
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg:${SCRIPT_DIR}:${SCRIPT_DIR}/scenario_runner:${CARLA_ROOT}/PythonAPI:${CARLA_ROOT}/PythonAPI/carla:${SCRIPT_DIR}/leaderboard:${PYTHONPATH}"
export SAVE_PATH="${SAVE_PATH:-${SCRIPT_DIR}/results_no_v}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/carla-runtime-${UID}}"
export VK_ICD_FILENAMES="${CARLA_ROOT}/nvidia_egl_icd.json"
export SDL_AUDIODRIVER="${SDL_AUDIODRIVER:-dummy}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

# Create necessary directories
mkdir -p "$SAVE_PATH"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

echo "============================================"
echo "Bench2Drive Stable RL Training (No-V Default)"
echo "============================================"
echo "CARLA_ROOT: $CARLA_ROOT"
echo "PYTHONPATH: $PYTHONPATH"
echo "SAVE_PATH: $SAVE_PATH"
echo "XDG_RUNTIME_DIR: $XDG_RUNTIME_DIR"
echo "VK_ICD_FILENAMES: $VK_ICD_FILENAMES"
echo "============================================"

# Parse arguments
MAX_STEPS="--max-train-steps 10000"
BATCH_SIZE="--batch-size 64"
GPU_ID="--gpu-id 0"
RESUME_FROM=""
QUICK_MODE=""
CRASH_COOLDOWN=""
EXCLUDE_TOWNS=""
VAD_CHECKPOINT=""
SAVE_BEV_STEPS="--save-bev-steps 500"
SAVE_BEV_DIR=""
ALLOW_INCOMPATIBLE_RESUME=""
FRESH_START=0
LAUNCHER_MAX_RESTARTS=20
LAUNCHER_RESTART_DELAY=30
TRAINER_PORT=30000

while [[ $# -gt 0 ]]; do
    case $1 in
        --steps)
            MAX_STEPS="--max-train-steps $2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="--batch-size $2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="--gpu-id $2"
            shift 2
            ;;
        --resume-from)
            RESUME_FROM="--resume-from $2"
            shift 2
            ;;
        --allow-incompatible-resume)
            ALLOW_INCOMPATIBLE_RESUME="--allow-incompatible-resume"
            shift
            ;;
        --quick)
            QUICK_MODE="--quick"
            shift
            ;;
        --crash-cooldown)
            CRASH_COOLDOWN="--crash-cooldown $2"
            shift 2
            ;;
        --exclude-towns)
            EXCLUDE_TOWNS="--exclude-towns $2"
            shift 2
            ;;
        --vad-checkpoint)
            VAD_CHECKPOINT="--vad-checkpoint $2"
            shift 2
            ;;
        --bev-steps)
            SAVE_BEV_STEPS="--save-bev-steps $2"
            shift 2
            ;;
        --bev-dir)
            SAVE_BEV_DIR="--save-bev-dir $2"
            shift 2
            ;;
        --restart-every|--debug)
            echo "Error: $1 has been removed and is no longer supported." >&2
            exit 2
            ;;
        --fresh-start)
            FRESH_START=1
            shift
            ;;
        --launcher-max-restarts)
            LAUNCHER_MAX_RESTARTS="$2"
            shift 2
            ;;
        --launcher-restart-delay)
            LAUNCHER_RESTART_DELAY="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

LATEST_CHECKPOINT="${SCRIPT_DIR}/vad_sac_no_v_checkpoints/checkpoint_latest.pt"

cleanup_carla() {
    mapfile -t carla_pids < <(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${TRAINER_PORT}" || true)
    if [[ ${#carla_pids[@]} -eq 0 ]]; then
        return
    fi

    echo "Cleaning up lingering CARLA on port ${TRAINER_PORT}: ${carla_pids[*]}"
    kill "${carla_pids[@]}" 2>/dev/null || true
    sleep 2

    mapfile -t carla_pids < <(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${TRAINER_PORT}" || true)
    if [[ ${#carla_pids[@]} -gt 0 ]]; then
        echo "Force killing lingering CARLA on port ${TRAINER_PORT}: ${carla_pids[*]}"
        kill -9 "${carla_pids[@]}" 2>/dev/null || true
        sleep 1
    fi
}

on_launcher_exit() {
    cleanup_carla
    exit 130
}

trap on_launcher_exit INT TERM

cd "$SCRIPT_DIR"

attempt=0
while (( attempt <= LAUNCHER_MAX_RESTARTS )); do
    CURRENT_RESUME_FROM="$RESUME_FROM"
    if [[ -z "$CURRENT_RESUME_FROM" ]]; then
        if (( attempt == 0 )); then
            if [[ $FRESH_START -eq 0 && -f "$LATEST_CHECKPOINT" ]]; then
                CURRENT_RESUME_FROM="--resume-from $LATEST_CHECKPOINT"
                echo "Auto-resuming from latest checkpoint: $LATEST_CHECKPOINT"
            fi
        else
            if [[ -f "$LATEST_CHECKPOINT" ]]; then
                CURRENT_RESUME_FROM="--resume-from $LATEST_CHECKPOINT"
                echo "Supervisor resuming from latest checkpoint: $LATEST_CHECKPOINT"
            fi
        fi
    fi

    cleanup_carla

    echo "--------------------------------------------"
    echo "Launcher attempt $((attempt + 1)) / $((LAUNCHER_MAX_RESTARTS + 1))"
    echo "Trainer port: ${TRAINER_PORT}"
    echo "Resume arg: ${CURRENT_RESUME_FROM:-<none>}"
    echo "--------------------------------------------"

    set -o pipefail
    python -u stable_train_vad_sac_no_v.py \
        $QUICK_MODE \
        $MAX_STEPS \
        $BATCH_SIZE \
        $GPU_ID \
        $CURRENT_RESUME_FROM \
        $ALLOW_INCOMPATIBLE_RESUME \
        $CRASH_COOLDOWN \
        $EXCLUDE_TOWNS \
        $VAD_CHECKPOINT \
        $SAVE_BEV_STEPS \
        $SAVE_BEV_DIR \
        2>&1 | tee "${SAVE_PATH}/stable_train_no_v_latest.log"
    trainer_status=${PIPESTATUS[0]}
    set +o pipefail

    if [[ $trainer_status -eq 0 ]]; then
        echo "Trainer exited successfully."
        exit 0
    fi

    attempt=$((attempt + 1))
    if (( attempt > LAUNCHER_MAX_RESTARTS )); then
        echo "Trainer exited with status ${trainer_status}. Exhausted launcher restart budget."
        exit "$trainer_status"
    fi

    echo "Trainer exited with status ${trainer_status}. Restarting in ${LAUNCHER_RESTART_DELAY}s..."
    sleep "$LAUNCHER_RESTART_DELAY"
done
