"""Build leakage-free BFCL-V4 Offline Core test splits and clustered train/route pools."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import bfcl_eval
from datasets import load_dataset

from src.data.schemas import AlocaSample, normalize_text, sha256_text, write_jsonl

OUT_DIR = Path("data/processed/bfcl_tools")

SINGLE_TURN_CATEGORIES: tuple[str, ...] = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
)

MULTI_TURN_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)

TOOLS_SYSTEM_PROMPT = (
    "You are a precise tool-calling assistant. Given a list of available functions and a user request, "
    "output valid <tool_call>{...}</tool_call> blocks only when a listed function applies. "
    "If no listed function is relevant or required parameters are missing, do NOT invoke any tool."
)

_FUNC_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"|([A-Za-z_][A-Za-z0-9_.]*)\s*\(')


def _read_bfcl_json(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_func_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", (name or "").strip().lower())


def _extract_test_signatures() -> tuple[list[AlocaSample], list[AlocaSample], set[str], set[str]]:
    """Load BFCL-V4 Offline Core test sets and collect normalized function & prompt signatures."""
    data_dir = Path(bfcl_eval.__file__).parent / "data"
    pa_dir = data_dir / "possible_answer"

    test_single: list[AlocaSample] = []
    test_multi: list[AlocaSample] = []
    forbidden_funcs: set[str] = set()
    forbidden_prompts: set[str] = set()

    for cat in SINGLE_TURN_CATEGORIES:
        q_file = data_dir / f"BFCL_v4_{cat}.json"
        if not q_file.exists():
            continue
        pa_file = pa_dir / f"BFCL_v4_{cat}.json"
        pa_map: dict[str, Any] = {}
        if pa_file.exists():
            for row in _read_bfcl_json(pa_file):
                pa_map[str(row["id"])] = row.get("ground_truth")

        for row in _read_bfcl_json(q_file):
            rid = str(row["id"])
            msgs = row.get("question", [[]])[0]
            user_text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
            funcs = row.get("function", [])
            fnames = sorted({_norm_func_name(f.get("name", "")) for f in funcs if f.get("name")})
            forbidden_funcs.update(fnames)
            forbidden_prompts.add(sha256_text(normalize_text(user_text)))

            prompt = (
                f"Available tools (JSON):\n{json.dumps(funcs, ensure_ascii=False)}\n\n"
                f"User request:\n{user_text}"
            )
            group_id = "|".join(fnames[:3]) if fnames else f"cat:{cat}"
            test_single.append(
                AlocaSample(
                    id=f"bfcl_{rid}",
                    domain="bfcl_tools",
                    split="test_single_turn",
                    group_id=group_id,
                    prompt=prompt,
                    system_prompt=TOOLS_SYSTEM_PROMPT,
                    reference=pa_map.get(rid),
                    metadata={
                        "bfcl_id": rid,
                        "test_category": cat,
                        "functions": funcs,
                        "function_names": fnames,
                        "user_text": user_text,
                        "is_irrelevance": "irrelevance" in cat,
                    },
                )
            )

    for cat in MULTI_TURN_CATEGORIES:
        q_file = data_dir / f"BFCL_v4_{cat}.json"
        if not q_file.exists():
            continue
        pa_file = pa_dir / f"BFCL_v4_{cat}.json"
        pa_map = {}
        if pa_file.exists():
            for row in _read_bfcl_json(pa_file):
                pa_map[str(row["id"])] = row.get("ground_truth")

        for row in _read_bfcl_json(q_file):
            rid = str(row["id"])
            turns = row.get("question", [])
            first_turn = ""
            if turns and isinstance(turns[0], list) and turns[0]:
                first_turn = str(turns[0][0].get("content", ""))
            forbidden_prompts.add(sha256_text(normalize_text(first_turn)))
            involved = sorted(str(c) for c in row.get("involved_classes", []))
            test_multi.append(
                AlocaSample(
                    id=f"bfcl_{rid}",
                    domain="bfcl_tools",
                    split="test_multi_turn",
                    group_id="|".join(involved) if involved else f"cat:{cat}",
                    prompt=first_turn,
                    system_prompt=TOOLS_SYSTEM_PROMPT,
                    reference=pa_map.get(rid),
                    metadata={
                        "bfcl_id": rid,
                        "test_category": cat,
                        "involved_classes": involved,
                        "initial_config": row.get("initial_config", {}),
                        "turns": turns,
                        "excluded_function": row.get("excluded_function", []),
                    },
                )
            )

    return test_single, test_multi, forbidden_funcs, forbidden_prompts


def _extract_func_names_from_text(text: str) -> list[str]:
    names: set[str] = set()
    for m in _FUNC_NAME_RE.finditer(text or ""):
        cand = m.group(1) or m.group(2)
        norm = _norm_func_name(cand)
        if len(norm) >= 3 and norm not in {"def", "function", "type", "string", "object", "array", "true", "false"}:
            names.add(norm)
    return sorted(names)


def _load_toolace_candidates(
    forbidden_funcs: set[str], forbidden_prompts: set[str], seen_prompts: set[str]
) -> tuple[list[AlocaSample], int]:
    """Load Team-ACE/ToolACE and drop any sample overlapping BFCL-V4 test schemas/prompts."""
    ds = load_dataset("Team-ACE/ToolACE", split="train")
    samples: list[AlocaSample] = []
    dropped_overlap = 0
    for idx, row in enumerate(ds):
        sys_prompt = str(row.get("system", ""))
        convs = row.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        user_msg = ""
        asst_msg = ""
        for turn in convs:
            role = str(turn.get("from", "")).lower()
            if role in {"user", "human"} and not user_msg:
                user_msg = str(turn.get("value", "")).strip()
            elif role in {"assistant", "gpt"} and user_msg and not asst_msg:
                asst_msg = str(turn.get("value", "")).strip()
                break
        if not user_msg or not asst_msg:
            continue

        phash = sha256_text(normalize_text(user_msg))
        if phash in forbidden_prompts or phash in seen_prompts:
            dropped_overlap += 1
            continue

        fnames = _extract_func_names_from_text(sys_prompt)
        if any(f in forbidden_funcs for f in fnames):
            dropped_overlap += 1
            continue

        seen_prompts.add(phash)
        cluster = "|".join(fnames[:3]) if fnames else f"toolace_misc_{idx % 50}"
        samples.append(
            AlocaSample(
                id=f"toolace_{idx}",
                domain="bfcl_tools",
                split="pool",
                group_id=cluster,
                prompt=f"{sys_prompt}\n\nUser request:\n{user_msg}",
                system_prompt=TOOLS_SYSTEM_PROMPT,
                reference=asst_msg,
                metadata={
                    "source": "Team-ACE/ToolACE",
                    "function_names": fnames,
                    "prompt_hash": phash,
                    "num_turns": len(convs),
                },
            )
        )
    return samples, dropped_overlap


def _load_apigen_mt_candidates(
    forbidden_funcs: set[str], forbidden_prompts: set[str], seen_prompts: set[str]
) -> tuple[list[AlocaSample], int]:
    """Load Salesforce/APIGen-MT-5k (multi-turn tool trajectories) without BFCL-V4 overlap."""
    ds = load_dataset("Salesforce/APIGen-MT-5k", split="train")
    samples: list[AlocaSample] = []
    dropped_overlap = 0
    for idx, row in enumerate(ds):
        tools_raw = row.get("tools", "[]")
        try:
            tools = json.loads(tools_raw) if isinstance(tools_raw, str) else list(tools_raw)
        except json.JSONDecodeError:
            tools = []
        fnames = sorted({_norm_func_name(t.get("name", "")) for t in tools if isinstance(t, dict) and t.get("name")})
        if any(f in forbidden_funcs for f in fnames):
            dropped_overlap += 1
            continue

        convs = row.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        user_msg = ""
        asst_msg = ""
        for turn in convs:
            role = str(turn.get("from", "")).lower()
            if role in {"user", "human"} and not user_msg:
                user_msg = str(turn.get("value", "")).strip()
            elif role in {"function_call", "assistant", "gpt"} and user_msg and not asst_msg:
                asst_msg = str(turn.get("value", "")).strip()
                break
        if not user_msg or not asst_msg:
            continue

        phash = sha256_text(normalize_text(user_msg))
        if phash in forbidden_prompts or phash in seen_prompts:
            dropped_overlap += 1
            continue

        seen_prompts.add(phash)
        cluster = f"apigen_mt:{'|'.join(fnames[:3])}" if fnames else f"apigen_mt_misc_{idx % 20}"
        samples.append(
            AlocaSample(
                id=f"apigen_mt_{idx}",
                domain="bfcl_tools",
                split="pool",
                group_id=cluster,
                prompt=f"Available tools (JSON):\n{json.dumps(tools, ensure_ascii=False)}\n\nUser request:\n{user_msg}",
                system_prompt=TOOLS_SYSTEM_PROMPT,
                reference=asst_msg,
                metadata={
                    "source": "Salesforce/APIGen-MT-5k",
                    "function_names": fnames,
                    "prompt_hash": phash,
                    "num_turns": len(convs),
                },
            )
        )
    return samples, dropped_overlap


def build_bfcl_tools(seed: int = 42, target_route_size: int = 2000) -> dict[str, Any]:
    """Build BFCL-V4 Offline Core test splits and cluster-disjoint train/route pools."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_single, test_multi, forbidden_funcs, forbidden_prompts = _extract_test_signatures()

    seen_prompts: set[str] = set()
    toolace_pool, dropped_toolace = _load_toolace_candidates(
        forbidden_funcs, forbidden_prompts, seen_prompts
    )
    apigen_pool, dropped_apigen = _load_apigen_mt_candidates(
        forbidden_funcs, forbidden_prompts, seen_prompts
    )
    full_pool = toolace_pool + apigen_pool

    # Group strictly by API cluster so zero API family leaks between train and route
    clusters: dict[str, list[AlocaSample]] = defaultdict(list)
    for s in full_pool:
        clusters[s.group_id].append(s)

    rng = random.Random(seed)
    cluster_keys = sorted(clusters.keys())
    rng.shuffle(cluster_keys)

    train_samples: list[AlocaSample] = []
    route_samples: list[AlocaSample] = []
    for key in cluster_keys:
        bucket = clusters[key]
        if len(route_samples) < target_route_size:
            for s in bucket:
                s.split = "route"
                route_samples.append(s)
        else:
            for s in bucket:
                s.split = "train"
                train_samples.append(s)

    write_jsonl(OUT_DIR / "train.jsonl", train_samples)
    write_jsonl(OUT_DIR / "route.jsonl", route_samples)
    write_jsonl(OUT_DIR / "test_single_turn.jsonl", test_single)
    write_jsonl(OUT_DIR / "test_multi_turn.jsonl", test_multi)

    manifest = {
        "counts": {
            "train": len(train_samples),
            "route": len(route_samples),
            "test_single_turn": len(test_single),
            "test_multi_turn": len(test_multi),
        },
        "sources": {
            "toolace_kept": len(toolace_pool),
            "apigen_mt_kept": len(apigen_pool),
            "dropped_overlap_toolace": dropped_toolace,
            "dropped_overlap_apigen_mt": dropped_apigen,
        },
        "cluster_counts": {
            "train": len({s.group_id for s in train_samples}),
            "route": len({s.group_id for s in route_samples}),
        },
        "forbidden_bfcl_function_count": len(forbidden_funcs),
        "forbidden_bfcl_prompt_count": len(forbidden_prompts),
        "seed": seed,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_bfcl_tools(seed=42, target_route_size=2000)
