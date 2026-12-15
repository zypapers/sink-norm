#!/bin/bash
# Runs for three supplementary checks. Forward passes only, one GPU.
#   1. sink-token check on all 16 models, census BOS policy  (~1-3 min/model)
#   2. cluster-count cutoff sweep, tau in {20..45} deg, the five core models (~0.5-3 min/model)
#   3. kinetic interaction-strength proxy beta_eff + sup_n n^2 I_n, the five core models (~1 min/model)
# A model whose result file already exists is skipped (each script also refuses to overwrite).
# A failed run stops this script with a nonzero exit status. The device is passed unchanged to every script.
# Peak VRAM ~20 GB (8B bf16 + eager attention at 256 tokens). Usage: bash scripts/camera_runs.sh [cuda:0]
set -euo pipefail
DEV="${1:-cuda:0}"
cd "$(dirname "$0")/.."
LOG=results/camera_runs_v001.log
CORE="gpt2medium pythia14b Llama321B Llama318B Qwen38B"
ALL="gpt2medium pythia14b gptneo13B opt13B bloom17B falcon7B phi2 gptj6B olmo1B olmo7B Llama321B Llama318B Qwen38B mistral7B gemma2_2B olmo2_7B"
quiet() { sed -E '/Warning|Loading|it\/s|deprecated/d'; }   # drops progress noise; never fails on empty output
run() {  # run <result file> <label> <script> <tag>
  if [ -e "$1" ]; then echo "skip $2" | tee -a "$LOG"; return 0; fi
  echo "== $2" | tee -a "$LOG"
  python3 "$3" --tag "$4" --device "$DEV" 2>&1 | quiet | tee -a "$LOG"
}
for t in $ALL; do
  run "results/camera_sink_bridge_${t}_v001.json" "bridge $t" src/analysis/camera_sink_bridge.py "$t"
done
for t in $CORE; do
  run "results/camera_cutoff_sweep_${t}_v001.json" "cutoff sweep $t" src/analysis/camera_cutoff_sweep.py "$t"
done
for t in $CORE; do
  run "results/camera_kinetic_proxy_${t}_v001.json" "kinetic proxy $t" src/kinetic/camera_kinetic_proxy.py "$t"
done
echo "done" | tee -a "$LOG"
