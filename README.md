# Aloca

**Aloca** is a research and engineering project investigating per-query pluggable skill adapters (PEFT / LoRA modules) for small frozen language models under explicit VRAM and latency budgets.

> **Status:** Stage 0 — repository scaffold created; awaiting Section 9 configuration & environment setup.

## Repository Layout

```text
aloca/
├── README.md                  # Project overview and reproduction commands
├── pyproject.toml             # Project metadata and planned dependencies
├── configs/                   # YAML configs for models, adapters, router, and VRAM budgets
├── scripts/
│   └── check_env.py           # Hardware, VRAM, Python stack, and model layer inspector
├── src/
│   ├── data/                  # Dataset loaders, group-disjoint splits (train/route/test), anti-leakage checks
│   ├── adapters/              # LoRA/IA3/DoRA training, static merging (TIES), hot-swap manager
│   ├── router/                # Utility label collection u_k(x), Domain (R1) & Utility (R2) routers
│   ├── eval/                  # Isolated graders (pytest sandbox for Python, SQLite/DuckDB for SQL, OOD)
│   └── profiling/             # Peak VRAM (NVML + torch.cuda) and warm/cold TTFT profiling
├── results/                   # Automatically logged JSON/CSV experiment outputs
└── paper/                     # Aloca paper draft and auto-generated tables/figures
```

## Environment Inspection

Run the environment checker (standard-library only; no weights or datasets are downloaded by default):

```bash
python scripts/check_env.py
```

To inspect a Hugging Face model's linear module names and detect multimodal/hybrid layers on `meta` device (requires `torch` and `transformers`, downloads config only, no model weights):

```bash
python scripts/check_env.py --inspect-model Qwen/Qwen3.5-4B
```
