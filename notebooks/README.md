# Notebooks

| notebook | purpose |
|---|---|
| `quickstart_colab.ipynb` | Run the package on Colab: install, tests, smoke runs, a full run, the report, one-question comparison, ablations |
| `phase0_t4_diagnostics.ipynb` | Before the next experiment, on a T4 (~2 h, everything on Drive): tests, GPU smoke run, `grpo diagnose` (model commit to pin, how off-policy Run 6's sampling was, whether the inherited repetition penalty moved the baseline, seconds per step for G = 6 and 12 in 4-bit and unquantised), the Run 6 reproduction, and one summary JSON to share back. Resumable: after a Colab disconnect, Runtime → Run all skips finished stages and continues the running one from its last save. `DRY_RUN = True` rehearses it on a CPU runtime in about 5 minutes |
| `precision_t4.ipynb` | After phase 0, on a T4 (~25 min, resumable, everything on Drive): `grpo precision` loads the model as float32, 4-bit, bfloat16 and float16 and measures speed, memory, NaN/inf and drift from float32 on identical work, then prints the `model:` lines for `configs/base.yaml` (precision and the commit to pin) |
| `noise_floor_t4.ipynb` | Stage 3, on a T4 (~1.5 h, resumable, everything on Drive): `configs/base.yaml` trained three times with only the seed changed; `grpo summarize` reports the mean, sd and range of the change in strict accuracy. The sd is the noise floor that later comparisons must beat |
| `archive/grpo_master.ipynb` | The self-contained teaching notebook that produced Run 6, preserved **exactly as run**. Every section explains intuition, mathematics and implementation before the code |

`archive/grpo_master.ipynb` is a historical artifact. Its statements superseded by later findings are listed in [`docs/LESSONS.md`](../docs/LESSONS.md): it attributes the baseline drop to 112-token truncation (runs 4 and 6 contradict this), it describes clipping as exactly inert at μ=1 (true only with `lora_dropout: 0.0`; it used 0.05), its significance verdicts use the standard error of a single proportion, and its dataset has the growth-label bug fixed in dataset version 2. The `src/grpo` package is the maintained implementation; `configs/run6.yaml` reproduces the notebook's settings.
