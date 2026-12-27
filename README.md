# Local LLM KV-Cache Benchmark (Kaggle Edition)

Self-contained repository for running the **Local LLM KV-Cache Lifecycle Management** benchmark (`PGDSF-KV` + `SARIA-Ghost` vs. `B0`–`B3` and `Oracle`) on a **Kaggle Tesla T4 GPU (Linux/CUDA)** with one command.

## Quick Start on Kaggle

1. **Push this directory to GitHub** as its own repository:
   ```bash
   git init
   git add .
   git commit -m "Initial Kaggle KV-cache benchmark repo"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git branch -M main
   git push -u origin main
   ```
2. **Upload `kaggle_runner.ipynb` to Kaggle** (or create a new notebook from it).
3. In Kaggle Notebook Settings:
   - **Accelerator:** `GPU T4 x2` (or `GPU T4`)
   - **Internet:** `ON`
4. In **Cell 2**, replace `REPO_URL` with your GitHub repository URL.
5. Click **Run All**:
   - **Cell 1** installs Python packages, builds CUDA `llama.cpp` (`llama-bench` + `llama-server`), and downloads `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` from Hugging Face.
   - **Cell 2** clones your repo and executes **`run_kaggle.py`**, producing:
     - `configs/hw_profiles.json` — measured T4 GPU prefill curve + cold/warm Linux disk bandwidth (`POSIX_FADV_DONTNEED`)
     - `results/sim_sweep.csv` & `results/sim_sweep.json` — 6-mode (`B0`–`B4` + `Oracle`) sweeps across Mooncake FAST'25 and Qwen-Bailian traces
     - `results/live_validation.csv` & `results/live_validation_summary.json` — live 20-request `llama-server` replay + slot I/O microbenchmark
     - `figures/*.png` — 5 charts
     - `results/report.html` — standalone HTML report (all charts embedded inline)

## Single-Command Local/Linux Usage

```bash
python run_kaggle.py \
  --model /kaggle/working/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --work-dir /kaggle/working/kv_output
```

Optional flags:
- `--max-reqs 5000` (default `5000`)
- `--ram-gib 2.0` (default `2.0` for apples-to-apples comparison with laptop runs; Experiment B automatically sweeps `0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0 GiB`)
- `--skip-live` (skip live `llama-server` replay and run calibration + trace sweeps only)
- `--llama-bin-dir /path/to/llama.cpp/build/bin` (auto-detected if omitted)
