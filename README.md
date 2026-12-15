# LayerNorm and RMSNorm Models Build Attention Sinks Differently — code and results

Code and result files accompanying the AAAI 2027 paper *LayerNorm and RMSNorm Models Build Attention Sinks Differently* (Zy Li, Seattle University). This repository lets a reader regenerate every number, table and figure in the paper from the released result files on a CPU, and rerun the measurements that produced those files on one GPU.

Many pretrained language models carry a massive activation on their first token, which also serves as an attention sink. Under causal masking the first token attends only to itself, so zeroing its outlier coordinates at one layer gives the next block an exactly known input. With this probe the paper finds that LayerNorm and RMSNorm models build the sink differently. In LayerNorm models, one of the two blocks immediately after formation rebuilds an ablated sink along its original direction, while RMSNorm models rebuild little there. The paper also compares interacting-particle clustering, a kinetic lost-in-the-middle theorem, and a sink-pinning hypothesis with the token geometry around the sink in pretrained models.

## What is here

- `src/models/`, `src/interventions/`: model loading with forward hooks, and the interventions on the residual stream (zeroing or scaling the outlier coordinates at one layer, and reweighting attention to position 0).
- `src/analysis/`: the restoration probes (formed-sink restoration ratio, partial ablation, outlier-set sizes), the sink-token check, the depth profiles and the cluster-count cutoff sweep, plus the scripts that collect the per-model results into one ledger.
- `src/observables/`: the five geometry observables of the token directions and their injection tests.
- `src/kinetic/`: the key–value retrieval prompts, the lost-in-the-middle sweep and the interaction-strength estimate used in the kinetic section.
- `src/theory/`: numerical checks of Proposition 1 and Lemma 1, and the measurements behind the constructor and restorer analysis.
- `src/figures/`: the scripts that write the paper's figures and tables; `src/verify_camera_numbers.py` re-derives the paper's numbers from `results/`.
- `src/data/build_prompts.py`: builds the prompt suite from Hugging Face datasets.
- `scripts/camera_runs.sh`: runs the sink-token check on all 16 models, and the cutoff sweep and the interaction-strength estimate on the five core models.
- `results/`: the JSON files behind every number in the paper.
- `figures/`, `tables/`: the paper's figures (PDF and PNG) and its two data tables (LaTeX), as rebuilt from `results/`.
- `data/SHA256SUMS`: checksums of the three prompt files the paper used. The prompt text itself is not redistributed; `src/data/build_prompts.py` rebuilds it from the source datasets.

## Requirements

Tested on Ubuntu 24.04 with Python 3.12.3, PyTorch 2.11.0 for CUDA 13.0, transformers 5.7.0 and one NVIDIA RTX PRO 6000 (96 GB).

- **Numbers, tables and figures from the released files:** CPU only. `pip install -r requirements-analysis.txt`.
- **Rerunning the measurements:** a CUDA GPU and `pip install -r requirements.txt` (PyTorch from https://pytorch.org for your CUDA version). The largest models (7B–8B parameters) run in bf16; the sink-token, cutoff and interaction-strength runs peak at about 20 GB of GPU memory. The Llama and Gemma checkpoints require accepting their licenses on Hugging Face.

## Reproduce the paper's numbers, tables and figures (CPU, about a minute)

```bash
pip install -r requirements-analysis.txt
export SOURCE_DATE_EPOCH=0                      # fixed creation date in the figure PDFs
python3 src/verify_camera_numbers.py            # 201 checks of the paper's numbers against results/
rm results/camera_ledger_v001.json results/camera_fill_summary_v001.json results/prop1_multi_verify_v001.json
python3 src/analysis/camera_ledger.py           # every per-model number in one ledger
python3 src/analysis/camera_fill_summary.py     # sink-token, cutoff-sweep and kinetic summaries
python3 src/theory/verify_prop1_multi.py        # Proposition 1, checked numerically
python3 src/figures/camera_figs.py              # Figures 1-3 and Table 2
python3 src/figures/fig_mcr.py                  # Figure 4
python3 src/figures/make_validation_table.py    # Table 1
git status --short                              # no output: every rebuilt file is identical
```

The three scripts that write the removed files refuse to overwrite an existing result, which is why they are deleted first.

## Reproduce the measurements (one GPU)

Measurement scripts write results under `results/`. Several refuse to overwrite existing files, while others replace combined summaries. Move the relevant outputs before rerunning them. Run all commands from the repository root.

1. **Prompts:** `python3 src/data/build_prompts.py`, then `(cd data && sha256sum -c SHA256SUMS)` to check the rebuilt files against the ones the paper used.
2. **Sink formation and restoration (Section 3):**
   - one-block restoration profiles: `python3 src/interventions/diag_ignition_scan.py` (five core models) and `python3 src/interventions/run_stage6_regen.py` (the other families);
   - partial ablation, write-back, direction and attention recovery: `python3 src/analysis/rebuttal_partial_ablation.py --models <tags>`, then `python3 src/analysis/rebuttal_E1_summary.py`;
   - outlier-set sizes: `python3 src/analysis/rebuttal_outlier_k.py --models <tags>`, then `python3 src/analysis/rebuttal_E4_summary.py`;
   - OLMo-1: `python3 src/analysis/rebuttal_olmo_regen.py`; Gemma-2 and Mistral with their BOS token: `python3 src/analysis/rebuttal_bos_remeasure.py --tag gemma2_2B` and `python3 src/theory/remeasure_mistral_bos.py`;
   - fragility (perplexity after zeroing the sink): `python3 src/interventions/run_stage6_mechanism.py` and `python3 src/analysis/rebuttal_fragility_extend.py`. Table 2's damage uses the first 16 prose prompts (256 tokens); the Section 4 pinning runs report perplexity on the first 200 prose prompts, so the two values differ for the same operation. The Section 5 comparison of the denominator drop after excluding $O$ with content-direction spread (`run_stage6_tradeoff.py`) uses nine models, GPT-2, GPT-Neo, Pythia, Falcon, Phi-2, Llama-3.2-1B, Llama-3.1-8B, Qwen3 and the sink-free OLMo-2 (its Gemma-2 row is the superseded run without BOS and is excluded); among the eight with a sink the rank correlation is 0.43 (p = 0.29);
   - restriction to prompts on which position 0 is the sink: `python3 src/analysis/camera_perprompt_rf.py --tag phi2` (and `--tag olmo1B`);
   - sink-token check on all 16 models, and cutoff sweep and interaction strength on the five core models: `bash scripts/camera_runs.sh [device]` (default `cuda:0`; models with a saved result are skipped, and a failed run stops the script).
   - Lemma 1, Proposition 1 and the constructor and restorer analysis: `python3 src/theory/measure_cO_ratio.py`, `verify_prop1.py`,
     `gate_decomposition.py`, `zero_input_write.py` and `abrupt_jump_profile.py` (each run as `python3 src/theory/<name>.py`);
   - restoration widths from the saved profiles (CPU): `python3 src/analysis/rebuttal_width_decomp.py`.
3. **Geometry and the flow theories (Section 4):**
   - depth profiles of the five observables: `python3 src/analysis/run_stage2.py`;
   - pinning: `python3 src/interventions/run_stage4_pathB.py`, `python3 src/interventions/run_stage4_dose.py --formation`, `python3 src/interventions/depth_read.py` (scaling the sink's value) and `python3 src/interventions/run_stage4_attn.py` (reweighting attention to position 0). The pinning results discussed in Section 4 use raw cluster counts on the first 64 content tokens of 200 prose prompts capped at 256 tokens. Projected intervention profiles were not measured. For the residual-suppression depth profiles in `depth_read.py`, GPT-2's sink is removed over a five-block window from its formation layer; the other models scale it at one block to the strongest dose that keeps perplexity within 10% (Pythia 0.5, Llama-3.2-1B 0.7, Llama-3.1-8B 0.6, Qwen3 0.6);
   - lost in the middle: `python3 src/kinetic/retrieval_sweep.py --model <hf name> --tag <tag> --n_prompts 25 --pairs <grid>`, with `--pairs 20,50,100,150` for GPT-2, `20,50,120,250` for Pythia, and `20,60,150,400,800` for both Llamas and Qwen3 (the script's defaults, 40 prompts and pairs `10,25,60`, were not used for the released runs); and the closed-form profile fit: `python3 src/kinetic/kinetic_predict.py`.
4. **Instrument validation (Table 1):** `python3 src/observables/injection_validation.py`, `python3 src/models/kg1_realmodel.py` and `python3 src/interventions/validate_R1.py`.

Then rebuild the ledger, summaries, tables and figures as in the CPU section.

## Where each result comes from

| Result files (`results/`) | Script | Used in |
|---|---|---|
| `camera_sink_bridge_<tag>_v001.json` | `src/analysis/camera_sink_bridge.py` | Sec. 2, Table 2 (last two columns) |
| `stage4_ignition_scan_v001.json`, `stage6_regen_<tag>_v001.json`, `mistral_bos_remeasure_v001.json`, `rebuttal_bos_gemma2_2B_v001.json`, `rebuttal_olmo_regen_<tag>_v001.json` | `diag_ignition_scan.py`, `run_stage6_regen.py`, `remeasure_mistral_bos.py`, `rebuttal_bos_remeasure.py`, `rebuttal_olmo_regen.py` | Sec. 3, Figures 1–2, Table 2 |
| `rebuttal_partial_ablation_<tag>_v001.json`, `rebuttal_E1_summary_v001.json` | `rebuttal_partial_ablation.py`, `rebuttal_E1_summary.py` | Sec. 3 (partial ablation, attention recovery), Figure 2b |
| `rebuttal_outlier_k_<tag>_v001.json`, `rebuttal_E4_summary_v001.json` | `rebuttal_outlier_k.py`, `rebuttal_E4_summary.py` | Sec. 3 (outlier-set sizes) |
| `rebuttal_width_decomp_v001.json`, `abrupt_jump_profile_v001.json` | `rebuttal_width_decomp.py`, `src/theory/abrupt_jump_profile.py` | Sec. 3 (formation, restoration width) |
| `stage6_mechanism_v001.json`, `rebuttal_fragility_extend_v001.json` | `run_stage6_mechanism.py`, `rebuttal_fragility_extend.py` | Sec. 3, Figure 3 |
| `camera_perprompt_rf_<tag>_v001.json` | `camera_perprompt_rf.py` | Sec. 2 (prompts on which position 0 is the sink) |
| `lemma_cO_ratio_v001.json`, `prop1_multi_verify_v001.json` | `src/theory/measure_cO_ratio.py`, `src/theory/verify_prop1_multi.py` | Lemma 1, Proposition 1 |
| `stage6_tradeoff_v001.json`, `sink_bridge_v001.json` | `run_stage6_tradeoff.py`, `src/interventions/sink_bridge.py` | Sec. 3 (OLMo-2), Sec. 5 |
| `stage2_depth_profiles_<tag>_v001.json`, `camera_cutoff_sweep_<tag>_v001.json` | `run_stage2.py`, `camera_cutoff_sweep.py` | Sec. 4 (clustering), Figure 4 |
| `stage4_pathB_*`, `stage4_dose_form_<tag>_v001.json`, `stage4_depthread_<tag>_v001.json`, `stage4_attn_<tag>_v001.json` | `run_stage4_pathB.py`, `run_stage4_dose.py`, `depth_read.py`, `run_stage4_attn.py` | Sec. 4 (pinning) |
| `stage5_ushape_<tag>_v001.json`, `camera_kinetic_proxy_<tag>_v001.json` | `src/kinetic/retrieval_sweep.py`, `src/kinetic/camera_kinetic_proxy.py` | Sec. 4 (lost in the middle) |
| `kg1_realmodel_gpt2medium_v001.json`, `validate_R1_*_v001.json` | `src/models/kg1_realmodel.py`, `src/interventions/validate_R1.py` | Table 1 |
| `camera_ledger_v001.json`, `camera_fill_summary_v001.json` | `src/analysis/camera_ledger.py`, `src/analysis/camera_fill_summary.py` | every per-model number; read by the figure and table scripts and by `verify_camera_numbers.py` |

Four summaries were computed directly from other released files, without a separate script: `stage2_nonmonotonicity_v001.json` and `stage2_theory_reaudit_v001.json` (from the depth profiles), `stage6_width_scorecard_v002.json` (restoration widths from the restoration profiles) and `stage7_mechanism_census_v002.json` (formed-sink restoration ratios and the restorer decomposition). Each lists its inputs in its `_meta` field, and `verify_camera_numbers.py` checks the numbers the paper takes from them.

## Names used in the code

- **Model tags:** `gpt2medium` (gpt2-medium), `gptneo13B` (EleutherAI/gpt-neo-1.3B), `opt13B` (facebook/opt-1.3b), `bloom17B` (bigscience/bloom-1b7), `gptj6B` (EleutherAI/gpt-j-6b), `pythia14b` (EleutherAI/pythia-1.4b), `falcon7B` (tiiuae/falcon-7b), `phi2` (microsoft/phi-2), `olmo1B` and `olmo7B` (allenai/OLMo-1B-hf, OLMo-7B-hf), `Llama321B` (meta-llama/Llama-3.2-1B), `Llama318B` (meta-llama/Llama-3.1-8B), `mistral7B` (mistralai/Mistral-7B-v0.1), `Qwen38B` (Qwen/Qwen3-8B), `gemma2_2B` (google/gemma-2-2b), `olmo2_7B` (allenai/OLMo-2-1124-7B).
- **File-name prefixes** (`stage2_`, `stage4_`, `stage6_`, `stage7_`, `rebuttal_`, `camera_`) record the order in which the analyses were run and carry no other meaning. Three other prefixes name what a file holds: `task_1_4_` the synthetic validation and `kg1_` the real-model validation (both Table 1), and `stage5_` the retrieval measurements (Section 4).
- **census** and `R_form`: the formed-sink restoration ratio $R_\mathrm{f}$. **ignition** and **jump layer**: the layer $j$ at which the sink first reaches half its peak. **width**: the restoration width. **kappa**: the write-back $\kappa$. **E1**, **E4**: the partial-ablation and outlier-set-size summaries.

## Definitions used throughout

- **Outlier set $O$:** the top four coordinates by squared activation, averaged over the tokens of each prompt and then over prompts, at the layer maximizing the maximum-to-median ratio over all coordinates. Calibration uses 20 prompts for the five models of Section 4 (GPT-2-medium, Pythia-1.4B, Llama-3.2-1B, Llama-3.1-8B and Qwen3-8B, in `src/analysis/depth_profiles.py`) and 16 prompts for the others. `src/interventions/run_stage6_regen.py`, also used for OLMo-1, caps calibration inputs at 256 tokens. The BOS re-measurements of Mistral and Gemma-2 (`src/theory/remeasure_mistral_bos.py`, `src/analysis/rebuttal_bos_remeasure.py`) calibrate at the model's context limit. The outlier-set-size sweep (`src/analysis/rebuttal_outlier_k.py`) re-selects the sets on 16 prompts without the 256-token cap. It reproduces the saved four coordinates in 12 of 13 models. For GPT-J it ranks coordinate 3563 fourth, where the saved set has 359. The paper uses the saved sets.
- **One-block restoration** $R_1(\ell)=\lVert(\tilde h_{\ell+1})_O\rVert/\lVert(h_{\ell+1})_O\rVert$ after zeroing $(h_\ell)_O$; norms are averaged over prompts before the ratio is taken. **Formed-sink restoration ratio** $R_\mathrm{f}=\max(R_1(j),R_1(j+1))$, the maximum taken after averaging.
- **Write-back** $\kappa=\langle\tilde w-w,\Delta\rangle/\lVert\Delta\rVert^2$, the share of the removed vector $\Delta$ that a block restores, averaged over per-prompt values.
- Position 0 is the first input token. No special tokens are inserted except for Mistral and Gemma-2, which are run with their BOS token.

## Citation

```bibtex
@inproceedings{li2027layernorm,
  title     = {LayerNorm and RMSNorm Models Build Attention Sinks Differently},
  author    = {Li, Zy},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code (`src/`, `scripts/` and the requirements files): MIT. Results (`results/`, `figures/`, `tables/` and `data/SHA256SUMS`): Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE`.
