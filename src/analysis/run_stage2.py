"""FULL depth-profile batch over the core model set.

Runs the observable suite (all 5) per layer, raw + outlier band k∈{1,2,3,4}, per
domain, bootstrap CIs, n_fix=128, on the 600-prompt 3-domain suite. bf16 forward (fp64
geometry accumulation regardless; bf16≪effect verified in src/models/kg1_realmodel.py, leg 2), memory-light. Saves
one JSON per model INCREMENTALLY (a crash/OOM mid-run keeps completed models; re-run
resumes by skipping existing outputs). Gated/failed models are logged and skipped.

Run: python3 run_stage2.py   (GPU; >10-min batch).
"""
import os, sys, json, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", "1")      # before torch/numpy: prompt-level threads parallelize
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import warnings; warnings.filterwarnings("ignore")
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from build_prompts import load_prompts
from depth_profiles import profile_model, RESULTS

MODELS = [
    ("gpt2-medium", "gpt2"),
    ("EleutherAI/pythia-1.4b", "gpt_neox"),
    ("meta-llama/Llama-3.2-1B", "llama"),
    ("Qwen/Qwen3-8B", "qwen3"),
    ("meta-llama/Llama-3.1-8B", "llama"),
]


def main():
    bd = load_prompts()
    print(f"prompt suite: { {k: len(v) for k, v in bd.items()} }; models: {len(MODELS)}", flush=True)
    for name, fam in MODELS:
        tag = name.split("/")[-1].replace("-", "").replace(".", "")
        out = os.path.join(RESULTS, f"stage2_depth_profiles_{tag}_v001.json")
        if os.path.exists(out):
            print(f"SKIP (already done): {name}", flush=True)
            continue
        try:
            t0 = time.time()
            print(f"START {name} ({fam})...", flush=True)
            prof = profile_model(name, fam, bd, device="cuda", dtype=torch.bfloat16, n_boot=1000, n_fix=128)
            json.dump(prof, open(out, "w"))
            dirs = {d: prof["domains"][d]["raw"]["E_dir"]["smoothing_direction"] for d in prof["domains"]}
            print(f"DONE  {name} in {time.time()-t0:.0f}s  ME={prof['ME_layer']} outliers={prof['outlier_dims']} "
                  f"E_dir_dir_by_domain={dirs} -> {os.path.relpath(out, os.path.join(os.path.dirname(__file__),'..','..'))}", flush=True)
        except Exception as e:
            print(f"FAILED {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            traceback.print_exc()
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("BATCH COMPLETE", flush=True)


if __name__ == "__main__":
    main()
