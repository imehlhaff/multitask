#!/bin/bash
# Train the SemEval toolkit grid (../03_toolkit.py writes the dataset files) with the repo's multitask toolkit
# (`python -m multitask`): three task structures with one method, plus the single-task baseline, each on 4 seeds.
# One array task per (structure, seed):
#   indices 0-3    by_category  one branch per technique category (seeds 42, 1, 2, 3)
#   indices 4-7    core         the four most co-occurring techniques share a branch; the others each have their own
#   indices 8-11   flat         one branch for every technique
#   indices 12-15  single_task  one model per technique, all 19 in turn (seeds 42, 1, 2, 3)
# Multi-task runs use METHOD (default famo_consf1_m5, the paper's best setup) with EXTRA (default --stage2, its
# two-stage training). Single-task runs are the paper's baseline: plain loss, no stage 2. Every run uses COMMON, by
# default --stop-metric auc: keep the epoch with the best mean validation AUC. The toolkit's default, mean weighted F1,
# is mostly the "no" class for rare techniques (a local test run scored 98 F1 with AUC 45 on Appeal_to_Popularity).
#
# Lines below an EDIT comment are cluster-specific. One-time setup, from this directory:
#
#   # The toolkit needs PyTorch (CPU build is enough: it only loads the small-BERT checkpoint) on top of the multitask env
#   python -c "import torch" || pip install torch --index-url https://download.pytorch.org/whl/cpu
#   # Data files and dataset YAMLs (YAMLs are gitignored, so make them here; needs ../clean/semeval_{train,dev}.csv)
#   python ../03_toolkit.py
#   mkdir -p results/logs results/errors
#   # Download the encoder once, so 16 jobs don't race to fill the Hugging Face cache (and in case compute nodes are
#   # offline)
#   python -c "from huggingface_hub import snapshot_download; snapshot_download('google/bert_uncased_L-2_H-128_A-2')"
#
# Submit:
#   sbatch run_toolkit.sbatch
# Other settings: e.g. the plain-loss version of the three structures, into the same results folders:
#   sbatch --array=0-11 --export=ALL,METHOD=plain,EXTRA= run_toolkit.sbatch
# Runs whose result.json exists are skipped, so after a failure resubmit only the failed indices.
# Smoke test first: one epoch, into smoke/ instead of results/ (sbatch passes your shell's variables on):
#   RESULTS=smoke COMMON="--stop-metric auc --epochs 1" sbatch --array=0,12 run_toolkit.sbatch
#
# Results go to results/<structure>/<run>/ (result.json, predictions.npz). Summarise each folder on its own:
# `multitask report` merges runs by name, and the structures share run names.
#   for d in by_category core flat single_task; do python -m multitask report results/$d; done

#SBATCH --job-name=semeval_toolkit
# EDIT: a GPU partition, with its QOS and account
#SBATCH --partition=ssd-gpu
#SBATCH --qos ssd
#SBATCH -A ssd
#SBATCH --mail-user=jgint@uchicago.edu
#SBATCH --mail-type=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# A guess: small BERT on 8,600 paragraphs of up to 512 word pieces. Single-task jobs train 19 models in turn, so they
# take longest; check their logs on the first seed before trusting this limit
#SBATCH --time=06:00:00
#SBATCH --array=0-15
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
COMMON=${COMMON---stop-metric auc}
# Where runs go: results/<structure>/. Set RESULTS=smoke for a test job, so its runs don't count as done
RESULTS=${RESULTS:-results}
SEEDS=(42 1 2 3)
STRUCTURES=(by_category core flat)

i=$SLURM_ARRAY_TASK_ID
seed=${SEEDS[$((i % 4))]}
if [ "$i" -lt 12 ]; then
    structure=${STRUCTURES[$((i / 4))]}
    data="semeval_techniques_${structure}.yaml"
    out="${RESULTS}/${structure}"
    args=(--method "$METHOD" $EXTRA)
else
    # Groups don't matter with one output per model, so use the flat file
    structure=single_task
    data="semeval_techniques_flat.yaml"
    out="${RESULTS}/single_task"
    args=(--method single_task)
fi

echo "Job ${SLURM_JOB_ID} array task ${i} on $(hostname): ${structure}, seed ${seed}, ${args[*]} ${COMMON}"
python -c "import multitask.train, tf_keras, transformers, torch, yaml; import tensorflow as tf; print('GPUs visible to TensorFlow:', tf.config.list_physical_devices('GPU'))"

# The seed jobs of one structure share its prepared-data folder, so prepare it once, under a lock (a dry run prepares
# the data and trains nothing)
mkdir -p "$out"
flock "$out/.prepare.lock" python -m multitask train --data "$data" --out "$out" "${args[@]}" $COMMON --seeds "$seed" --dry-run
python -m multitask train --data "$data" --out "$out" "${args[@]}" $COMMON --seeds "$seed"
