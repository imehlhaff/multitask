#!/bin/bash
# Train the CAP toolkit grid (../03_toolkit.py writes the dataset files) with the repo's multitask toolkit
# (`python -m multitask`): two task structures with one method, each on 4 seeds, and optionally the single-task baseline.
# One array task per (structure, seed):
#   indices 0-3   by_major     one branch per major topic, shared by its subtopics (seeds 42, 1, 2, 3)
#   indices 4-7   flat         one branch for every subtopic
#   indices 8-43  single_task  one model per subtopic: 162 models per seed, so each job trains a chunk of
#                              SINGLE_CHUNK (default 18) in turn. Seed = (index - 8) // 9, chunk = (index - 8) % 9.
#                              Not in the default array: about 650 trainings for 4 seeds. Submit with --array=8-43
#                              (or 8-16 for seed 42 only).
# Multi-task runs use METHOD (default famo_consf1_m5, the paper's best setup) with EXTRA (default --stage2, its
# two-stage training). Every run uses COMMON. Its default:
#   --stop-metric auc   keep the epoch with the best mean validation AUC. The default, mean weighted F1, hardly moves
#                       here: each subtopic is "no" for over 95% of sentences, so weighted F1 is mostly the "no" class.
#   --max-length 64     95% of sentences have at most 38 words
#   --fast-batches 8    batches of similar length, padded only to their longest sentence
#
# Lines below an EDIT comment are cluster-specific. One-time setup, from this directory:
#
#   # The toolkit needs PyTorch (CPU build is enough: it only loads the small-BERT checkpoint) on top of the multitask env
#   python -c "import torch" || pip install torch --index-url https://download.pytorch.org/whl/cpu
#   # Dataset YAMLs (gitignored, so make them here; needs ../clean/cap_{train,val,test}.csv from ../02_split.py)
#   python ../03_toolkit.py
#   mkdir -p results/logs results/errors
#   # Download the encoder once, so the jobs don't race to fill the Hugging Face cache (and in case compute nodes are
#   # offline)
#   python -c "from huggingface_hub import snapshot_download; snapshot_download('google/bert_uncased_L-2_H-128_A-2')"
#
# Submit:
#   sbatch run_toolkit.sbatch
# Other settings: e.g. the plain-loss version of both structures, into the same results folders:
#   sbatch --array=0-7 --export=ALL,METHOD=plain,EXTRA= run_toolkit.sbatch
# Runs whose result.json exists are skipped, so after a failure resubmit only the failed indices.
# Smoke test first: one epoch, into smoke/ instead of results/ (sbatch passes your shell's variables on):
#   RESULTS=smoke COMMON="--stop-metric auc --max-length 64 --fast-batches 8 --epochs 1" SINGLE_CHUNK=2 \
#       sbatch --array=0,8 run_toolkit.sbatch
#
# Results go to results/<structure>/<run>/ (result.json, predictions.npz). Summarise each folder on its own:
# `multitask report` merges runs by name, and the structures share run names. Its per-task F1 is mostly the "no"
# class; for subtopic and major-topic accuracy and macro-F1, take the argmax over the heads in predictions.npz.
#   for d in by_major flat single_task; do python -m multitask report results/$d; done

#SBATCH --job-name=cap_toolkit
# EDIT: a GPU partition, with its QOS and account
#SBATCH --partition=ssd-gpu
#SBATCH --qos ssd
#SBATCH -A ssd
#SBATCH --mail-user=jgint@uchicago.edu
#SBATCH --mail-type=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# A guess: small BERT on 114k sentences of up to 64 word pieces, with 162 heads. Single-task jobs train 18 models in
# turn, so they take longest; check the first job's log before trusting this limit
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=results/logs/%x_%A_%a.out
#SBATCH --error=results/errors/%x_%A_%a.out

set -eo pipefail

module load python
source activate multitask
# After activation: conda's activate scripts read unset variables
set -u
# `module load python` puts the cluster Anaconda's old libstdc++ on LD_LIBRARY_PATH, ahead of the env's own. SciPy
# (imported by the toolkit through scikit-learn) needs the newer one, or fails with "CXXABI_1.3.15 not found".
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# TensorFlow compiles some GPU kernels at runtime and needs CUDA's libdevice and ptxas for it, from pip's
# nvidia-cuda-nvcc-cu12. Put its ptxas ahead of older ones on PATH. Without this, the first GPU op fails with "JIT
# compilation failed".
NVCC_DIR="$(python -c 'import site; print(site.getsitepackages()[0])')/nvidia/cuda_nvcc"
if [ -d "$NVCC_DIR" ]; then
    export PATH="$NVCC_DIR/bin:$PATH"
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$NVCC_DIR"
else
    echo "Warning: $NVCC_DIR not found; GPU kernels may fail to compile" >&2
fi

cd "$SLURM_SUBMIT_DIR"
# The repo root, so `import multitask` uses this checkout's toolkit even if the package isn't pip-installed in the env
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=1
# Write output as it happens, so the log is current and complete if the job crashes
export PYTHONUNBUFFERED=1

METHOD=${METHOD:-famo_consf1_m5}
EXTRA=${EXTRA---stage2}
COMMON=${COMMON---stop-metric auc --max-length 64 --fast-batches 8}
SINGLE_CHUNK=${SINGLE_CHUNK:-18}
# Where runs go: results/<structure>/. Set RESULTS=smoke for a test job, so its runs don't count as done
RESULTS=${RESULTS:-results}
SEEDS=(42 1 2 3)
STRUCTURES=(by_major flat)

i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 8 ]; then
    structure=${STRUCTURES[$((i / 4))]}
    seed=${SEEDS[$((i % 4))]}
    data="cap_subtopics_${structure}.yaml"
    out="${RESULTS}/${structure}"
    args=(--method "$METHOD" $EXTRA)
else
    # Groups don't matter with one output per model, so use the flat file. This job's chunk of the subtopic tasks:
    structure=single_task
    seed=${SEEDS[$(((i - 8) / 9))]}
    chunk=$(((i - 8) % 9))
    data="cap_subtopics_flat.yaml"
    out="${RESULTS}/single_task"
    tasks=$(python -c "
import sys, yaml
names = [t['name'] for t in yaml.safe_load(open('$data'))['tasks']]
print(','.join(names[$chunk * $SINGLE_CHUNK:($chunk + 1) * $SINGLE_CHUNK]))")
    if [ -z "$tasks" ]; then
        echo "Chunk $chunk is past the last task; nothing to train"
        exit 0
    fi
    args=(--method single_task --tasks "$tasks")
fi

echo "Job ${SLURM_JOB_ID} array task ${i} on $(hostname): ${structure}, seed ${seed}, ${args[*]} ${COMMON}"
python -c "import multitask.train, tf_keras, transformers, torch, yaml; import tensorflow as tf; print('GPUs visible to TensorFlow:', tf.config.list_physical_devices('GPU'))"

# Jobs that train the same tasks share a prepared-data folder, so prepare it once, under a lock (a dry run prepares the
# data and trains nothing)
mkdir -p "$out"
flock "$out/.prepare.lock" python -m multitask train --data "$data" --out "$out" "${args[@]}" $COMMON --seeds "$seed" --dry-run
python -m multitask train --data "$data" --out "$out" "${args[@]}" $COMMON --seeds "$seed"
