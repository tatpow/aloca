# Aloca (Adaptive Local Conditional Adapters)

Aloca is an empirical study of pluggable per-query LoRA adapters and routing mechanisms for a frozen small language model (`Qwen/Qwen3.5-4B`) compared against a larger monolithic checkpoint (`Qwen/Qwen3.5-9B`) under explicit VRAM and latency budgets.

All measurements run locally on native Windows 11 with an NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), 32 GB RAM, and an NVMe SSD, with `enable_thinking=False` across every model and run. Data splits are strictly group-disjoint across training, routing, and evaluation (`0` leakage violations in `results/anti_leakage_audit.json`). Every metric in this README comes directly from committed JSON logs in `results/`.

## Main findings

1. Small model with LoRA outperforms the larger 4-bit monolith under lower VRAM. In 4-bit NF4 precision, `Qwen3.5-4B` plus a 124 MiB LoRA adapter (`B1`, 2-domain) uses 6,066 MiB peak allocated VRAM (4.1 GiB less than `Qwen3.5-9B` 4-bit at 10,298 MiB), matches `9B` on BIRD-dev SQL (40.00% vs 40.00%, `p = 1.0`), and beats `9B` on BFCL-V4 Tool Use by 41.19 percentage points (76.26% vs 35.07%, `p = 0.0`). In bf16, `9B` requires ~18.2 GiB and does not fit on a 16 GB GPU.
2. A compact neural gate solves per-query routing. A 2-layer MLP (`2A`, 2.52 MiB, 0.10 ms CPU latency) reading mean-pooled prompt hidden states from the already-loaded `Qwen3.5-4B` backbone reaches 99.57% routing accuracy, 97.5% correct `k=0` abstention on unseen `IFEval-200`, and 58.18% end-to-end accuracy across 1,626 test queries, matching the Oracle `B4` ceiling of 58.24% (1 sample difference, `p = 0.50`). It outperforms both a bag-of-words `TF-IDF` baseline (47.05%) and an external `BAAI/bge-small-en-v1.5` encoder (127 MiB RAM, 95.6 ms CPU latency, 57.50%).
3. At three domains (`SQL`, `Tools`, `Biomed`), a single `Universal LoRA r=16` (`B1_3dom`, 59.47%) still matches or slightly edges out isolated specialists with routing (`2A`, 58.18%, `p = 0.196`) and Oracle `B4` (58.24%). On the close pair (`SQL + Tools`), shared training produces positive transfer (`B1` beats `B4_Tools` at 75.18% vs 72.66%, `p = 0.049`).
4. Isolation and `k=0` abstention already matter for two failure modes. Keeping an aggressive narrow specialist (`B4_Biomed`) attached drops out-of-domain `IFEval-200` accuracy by 20.50 percentage points (70.00% to 49.50%). Compressing three specialists via `TIES-SVD r=16` causes asymmetric interference and drops SQL to 31.82% (7.88 percentage points below `B4_SQL`, `p = 0.0025`).
5. Unsupervised joint training (`L3`, `ResidualCosineGate` with K-means init and DeepSeek-V3 style load-balancing bias) kept balanced batches during training (`[1670, 1702, 1428]` across 4,800 samples) without collapse, yet routed all 1,746 test queries to a single adapter (`exp_1`), yielding 59.29% closed-set accuracy (virtually identical to `B1_3dom` at 59.47%, `p = 0.887`).

## VRAM Pareto frontier (`Qwen3.5-4B` vs `Qwen3.5-9B`)

| Model and mode | Peak VRAM alloc | Adapter size | `bird_dev_330` (SQL) | `bfcl_single_turn_strat` (Tools) | `biomed_mcqa_400` | `mixed_b` (120) | `ifeval_200` (OOD) | `mmlu_pro_140` (OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4B-4bit B0` (base) | 5,943 MiB | 0 MiB | 33.94% (112/330) | 17.81% (99/556) | - | - | - | - |
| `4B-4bit + B1` (2-dom `r=16`) | 6,066 MiB | 123.9 MiB | 40.00% (132/330) | 76.26% (424/556) | - | - | - | - |
| `4B-bf16 B0` (base) | 13,883 MiB | 0 MiB | 36.36% (120/330) | 31.29% (174/556) | 35.00% (140/400) | 28.33% | 70.00% | 40.00% |
| `4B-bf16 B1` (2-dom `r=16`) | 11,113 MiB | 123.9 MiB | 40.00% (132/330) | 75.18% (418/556) | - | 30.83% | 71.00% | 55.00% |
| `4B-bf16 B2` (2-dom `r=32`) | 11,242 MiB | 247.8 MiB | 39.09% (129/330) | 71.58% (398/556) | - | 36.67% | 71.50% | 56.43% |
| `4B-bf16 B3a` (2-dom TIES-SVD `r=16`) | 11,797 MiB | 123.9 MiB | 36.36% (120/330) | 72.30% (402/556) | - | 29.17% | 73.50% | 54.29% |
| `4B-bf16 B3b` (2-dom TA cat `r=32`) | 11,242 MiB | 247.8 MiB | 38.79% (128/330) | 73.56% (409/556) | - | 30.00% | 73.50% | 54.29% |
| `4B-bf16 B4` specialists (`r=16`) | 8,519 to 14,007 MiB | 123.9 MiB each | 39.70% (131/330) | 72.66% (404/556) | 54.00% (s42) / 57.25% (s123) | 34.17% (SQL) | 49.50% (Biomed) | 52.86% (Biomed) |
| `9B-4bit B5` (monolith) | 10,298 MiB | 0 MiB | 40.00% (132/330) | 35.07% (195/556) | 48.25% (193/400) | 31.67% | 74.00% | 48.57% |
| `9B-bf16` (calculated) | ~18.2 GiB | - | OOM (>16 GB) | OOM (>16 GB) | OOM (>16 GB) | OOM | OOM | OOM |

Early `B0` and `B4_SQL/Tools` bf16 runs did not yet use the `MAX_BATCH_CHARS=14000` batch cap added before `B1`, `B2`, `B3`, `B4_Biomed`, and `L3`.

## Router comparison across 1,626 test queries

Every router sees only the raw user `prompt` (no `system_prompt`).

| Level and method | Extra memory / `T_route` | Route acc | OOD `k=0` (`IFEval`) | End-to-end (1,626) | 95% Wilson CI | McNemar vs `Oracle B4` |
|---|---:|---:|---:|---:|---:|---:|
| 0. `B0` (`4B` base) | 0 MiB / 0 ms | - | 100.0% | 38.75% (630) | [36.4%, 41.1%] | - |
| 0. `B5` (`9B-4bit` monolith) | 10.30 GiB / 0 ms | - | - | 45.26% (736) | [42.9%, 47.7%] | - |
| 0. `B1_3dom` (`Universal LoRA r=16`) | 123.9 MiB / 0 ms | - | 0.0% | 59.47% (967) | [57.1%, 61.8%] | - |
| 1. `R1 TF-IDF` (CPU) | 0 MiB VRAM / 1.04 ms | 59.23% | 54.1% (22.0%) | 47.05% (765) | [44.6%, 49.5%] | -11.2 pp |
| 2B. `BGE-small ProtoCos` (`gamma=0.78`) | 127 MiB RAM / 95.6 ms | 74.11% | 95.3% (100.0%) | 50.43% (820) | [48.0%, 52.9%] | -7.8 pp |
| 2B. `BGE-small MLP` (`tau=0.0`) | 127 MiB + 0.19 MiB / 95.6 ms | 96.19% | 94.4% (93.5%) | 57.50% (935) | [55.1%, 59.9%] | -0.74 pp (`p=0.012`) |
| 2A. `Qwen Hidden ProtoCos` (`gamma=0.83`) | 0 MiB model / ~0.1 ms | 88.25% | 95.3% (100.0%) | 55.54% (903) | [53.1%, 57.9%] | -2.7 pp |
| 2A. `Qwen Hidden MLP` (`h_mean, tau=0.0`) | 2.52 MiB / 0.10 ms | 98.59% | 93.2% (89.0%) | 58.12% (945) | [55.7%, 60.5%] | -0.12 pp (`p=0.50`) |
| 2A. `Qwen Hidden MLP` (`h_mean, tau=0.95`) | 2.52 MiB / 0.10 ms | 99.57% | 98.5% (97.5%) | 58.18% (946) | [55.8%, 60.6%] | -0.06 pp |
| 3. `L3 Joint Closed` (no `k=0`) | 3x123.9 + 5.06 MiB | - | 0.0% | 59.29% (964) | [56.9%, 61.7%] | +1.05 pp (`p=0.299`) |
| 3. `L3 Joint OOD` (binary `k=0` head) | 3x123.9 + 5.06 MiB | - | 78.5% (64.0%) | 58.36% (949) | [56.0%, 60.7%] | +0.12 pp (`p=0.939`) |
| 4. `Oracle B4` (ceiling) | 3x123.9 MiB | 100.0% | 100.0% | 58.24% (947) | [55.8%, 60.6%] | baseline |

Measured adapter switching overhead (15 repeated swaps of 123.9 MiB LoRA adapters on NVMe SSD + RTX 5060 Ti, from `results/stage1b_router_summary.json`): cold SSD load `p50 = 113.9 ms` (`p95 = 135.4 ms`), warm RAM load `p50 = 76.5 ms`, `k=0` `disable_adapter` toggle `p50 = 28.4 ms`, peak VRAM delta during swap `+1,945 MiB` (8,154 to 10,099 MiB).

## Repository layout

```text
aloca/
├── configs/experiment.yaml          # Hardware, models, datasets, and protocol config
├── scripts/check_env.py             # Environment and Qwen3.5 meta-device inspector
├── src/
│   ├── data/                        # Loaders (BIRD-SQL, BFCL-V4, MedMCQA, OOD, Mixed) and anti-leakage audit
│   ├── adapters/                    # Completion-only LoRA trainer, B3 safetensors merge, L3 Joint Gated LoRA
│   ├── router/                      # TF-IDF routers (R1/R2), Level 2A/2B neural routers, hot-swap benchmark
│   ├── eval/                        # Binary graders, resumable eval runner, L3 eval, McNemar/Wilson stats
│   └── profiling/                   # CUDA/NVML memory tracking and run-metadata logger
├── tests/                           # 31 pytest unit tests
├── results/                         # Tracked JSON summaries and audit logs
└── paper/                           # Research workflow notes and 1-page FII RUDN pitch PDF
```

## Reproduction

```bash
# 1. Inspect environment and Qwen3.5 text-backbone layers (config only, no weights)
python scripts/check_env.py --inspect-model Qwen/Qwen3.5-4B

# 2. Build datasets and verify zero group/question leakage
python -m src.data.bird_sql
python -m src.data.bfcl_tools
python -m src.data.ood_and_mixed
python -m src.data.biomed_mcqa
python -m src.data.make_eval_subsets
python -m src.data.anti_leakage

# 3. Run unit tests (31 tests)
pytest -v

# 4. Reproduce specialists, static merges, universal baselines, and Level 3
python -m src.adapters.train_lora --domain bird_sql --output-dir checkpoints/aloca_4b_sql_s42 --run-name aloca_4b_sql_s42 --max-samples 1600 --seed 42
python -m src.adapters.train_lora --domain bfcl_tools --output-dir checkpoints/aloca_4b_tools_s42 --run-name aloca_4b_tools_s42 --max-samples 1600 --seed 42
python -m src.adapters.train_lora --domain biomed_mcqa --output-dir checkpoints/aloca_4b_biomed_s42 --run-name aloca_4b_biomed_s42 --max-samples 1600 --seed 42
python -m src.adapters.merge_adapters --device cuda:0
python -m src.adapters.train_lora --domain universal_3dom --output-dir checkpoints/aloca_4b_univ3_r16_s42 --run-name aloca_4b_univ3_r16_s42 --max-samples 1600 --seed 42
python -m src.adapters.train_joint_gated_lora --output-dir checkpoints/aloca_4b_joint_moe_s42 --run-name aloca_4b_joint_moe_s42 --max-samples 1600 --seed 42

# 5. Evaluate routers and regenerate full statistical report
python -m src.router.router_exp --cal-per-class 40
python -m src.router.neural_routers
python -m src.eval.eval_joint_gated --checkpoint-dir checkpoints/aloca_4b_joint_moe_s42
python -m src.eval.stats_report --out results/full_stats_report.json
```

## License

MIT License. See [LICENSE](LICENSE).
