"""Run 30-question standard + 8-question pure-Chinese paraphrase live verification for v0.1.4."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from llm_client import ask_llm, stream_llm
from rag_store import get_rag

BASE_DIR = Path(__file__).resolve().parent
DATASET_V2 = BASE_DIR / "eval_dataset_v2.json"
PARAPHRASE_V4 = BASE_DIR / "eval_paraphrase_v4.json"
RESULTS_PATH = BASE_DIR / "eval_results_v4.json"


def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        raise RuntimeError("请先在当前命令行临时设置 LLM_API_KEY 环境变量。")

    rag = get_rag()
    print(f"RAG_CHUNKS_LOADED: {rag.doc_count} (tables={rag.structured_tables_count}, lsa={rag.has_lsa})")

    sse_events = list(
        stream_llm(
            messages=[{"role": "user", "content": "用一句话说明 SEM2 世界模型为什么要用语义掩码过滤特征？"}],
            mode="world_model",
            use_rag=True,
            gate_threshold=4.5,
            fallback_to_llm=False,
            temperature=0.1,
            max_tokens=1600,
        )
    )
    done_ev = [e for e in sse_events if e.get("type") == "done"]
    assert done_ev, sse_events
    smoke = {
        "sse_ttft_ms": done_ev[-1]["ttft_ms"],
        "sse_latency_ms": done_ev[-1]["latency_ms"],
        "rag_top_score": done_ev[-1].get("top_score", 0.0),
        "model": done_ev[-1].get("model", ""),
    }
    print("SSE_SMOKE_OK:", json.dumps(smoke, ensure_ascii=False))

    ds = json.loads(DATASET_V2.read_text(encoding="utf-8"))
    ps = json.loads(PARAPHRASE_V4.read_text(encoding="utf-8"))

    items: list[dict[str, Any]] = []
    for item in ds:
        qid, q, mode, cat = item["id"], item["question"], item["mode"], item["category"]
        rag_res = ask_llm(
            messages=[{"role": "user", "content": q}],
            mode=mode,
            temperature=0.1,
            max_tokens=1600,
            use_rag=True,
            gate_threshold=4.5,
            fallback_to_llm=False,
        )
        time.sleep(0.2)
        items.append(
            {
                "id": qid,
                "category": cat,
                "mode": mode,
                "question": q,
                "ground_truth": item["ground_truth"],
                "rag": {
                    "reply": rag_res["reply"],
                    "latency_ms": rag_res["latency_ms"],
                    "usage": rag_res["usage"],
                    "retries": rag_res["retries"],
                    "rag_gated": rag_res["rag_gated"],
                    "top_score": rag_res["top_score"],
                    "rag_sources": rag_res["rag_sources"],
                    "rag_hits": rag_res["rag_hits"],
                    "model": rag_res.get("model", ""),
                },
            }
        )
        print(f"[{qid}|{cat}] top={rag_res['top_score']} gated={rag_res['rag_gated']} lat={rag_res['latency_ms']}ms tok={rag_res['usage'].get('total_tokens', 0)}")

    p_items: list[dict[str, Any]] = []
    for item in ps:
        qid, q, mode = item["id"], item["question"], item["mode"]
        rag_res = ask_llm(
            messages=[{"role": "user", "content": q}],
            mode=mode,
            temperature=0.1,
            max_tokens=1600,
            use_rag=True,
            gate_threshold=4.5,
            fallback_to_llm=False,
        )
        time.sleep(0.2)
        p_items.append(
            {
                "id": qid,
                "mode": mode,
                "question": q,
                "ground_truth": item["ground_truth"],
                "rag": {
                    "reply": rag_res["reply"],
                    "latency_ms": rag_res["latency_ms"],
                    "usage": rag_res["usage"],
                    "retries": rag_res["retries"],
                    "rag_gated": rag_res["rag_gated"],
                    "top_score": rag_res["top_score"],
                    "rag_sources": rag_res["rag_sources"],
                    "rag_hits": rag_res["rag_hits"],
                    "model": rag_res.get("model", ""),
                },
            }
        )
        print(f"[{qid}|paraphrase] top={rag_res['top_score']} gated={rag_res['rag_gated']} lat={rag_res['latency_ms']}ms tok={rag_res['usage'].get('total_tokens', 0)}")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "version": "v0.1.4",
                "rag_chunks": rag.doc_count,
                "structured_tables": rag.structured_tables_count,
                "has_lsa": rag.has_lsa,
                "smoke": smoke,
                "items": items,
                "paraphrase_items": p_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("SAVED:", RESULTS_PATH)


if __name__ == "__main__":
    main()
