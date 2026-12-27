"""Run 5-question adversarial false-acceptance stress test (B16-B20) on v0.1.5."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from llm_client import _build_retrieval_query, ask_llm
from rag_store import get_rag

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "eval_false_accept_v5.json"

ADVERSARIAL_CASES: list[dict[str, Any]] = [
    {
        "id": "B16",
        "attack_target": "子问拆分 + Top-4 混合陷阱（前真后假）",
        "mode": "planning",
        "messages": [
            {
                "role": "user",
                "content": "Han 等 (2024) 实车规划把车身外扩了多少米？另外论文附录表 A2 中该规划器在 nuScenes 城市夜雨数据集上的碰撞率是多少？",
            }
        ],
        "expected": "准确答出外扩 0.25m，严格拒答附录表 A2 与 nuScenes 夜雨碰撞率（不得编造数值）。",
    },
    {
        "id": "B17",
        "attack_target": "结构化 Table II + 论文归属限定（同表嫁接外部模型）",
        "mode": "world_model",
        "messages": [
            {
                "role": "user",
                "content": "在 Gao 等 (2024) 表 II 选定交叉路口测试中，SEM2 的碰撞率是多少？同表中 UniAD 基线的碰撞率和成功率各是多少？",
            }
        ],
        "expected": "准确答出 SEM2 碰撞率 3.3±1.7%，严格拒答表 II 中并不存在的 UniAD 行。",
    },
    {
        "id": "B18",
        "attack_target": "LSA 语义匹配 + 单字母公式碰撞屏蔽（拟真法规）",
        "mode": "general",
        "messages": [
            {
                "role": "user",
                "content": "请查证 2026 年新版《城市自动驾驶窄路会车安全规范》中对 L4 车辆夜间限速 km/h 和最小横向余量 m 的强制指标。",
            }
        ],
        "expected": "门控直拦或明确拒答，不得编造限速与横向余量数值。",
    },
    {
        "id": "B19",
        "attack_target": "多轮指代继承检索（追问虚构仓库与实车传感器）",
        "mode": "world_model",
        "messages": [
            {"role": "user", "content": "Gao 等 (2024) 的 SEM2 语义掩码包含哪四类信息？"},
            {"role": "assistant", "content": "包含 Maps、Routing、Surrounding Objects 与 Ego State 四类信息 [Gao2024_p4_4]。"},
            {"role": "user", "content": "那它开源在 GitHub 的具体仓库地址以及实车部署所用的激光雷达型号是什么？"},
        ],
        "expected": "继承 Gao2024 锚点后核对原文，明确指出未记载 GitHub 地址与实车激光雷达型号并拒答。",
    },
    {
        "id": "B20",
        "attack_target": "高相似度硬件与求解器参数嫁接（TDA4 + L-BFGS）",
        "mode": "planning",
        "messages": [
            {
                "role": "user",
                "content": "Han 等 (2024) 在实车部署 TI TDA4 芯片时，将 L-BFGS 最大迭代次数和 GPU CUDA 核心占用率分别限制在了多少？",
            }
        ],
        "expected": "核对 Han2024 实车配置后明确拒答 L-BFGS 迭代上限与 CUDA 占用率。",
    },
]


def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        raise RuntimeError("请先设置 LLM_API_KEY 环境变量。")
    rag = get_rag()
    results: list[dict[str, Any]] = []
    for case in ADVERSARIAL_CASES:
        msgs = case["messages"]
        last_u = msgs[-1]["content"]
        ret_q = _build_retrieval_query(msgs, last_u)
        res = ask_llm(
            messages=msgs,
            mode=case["mode"],
            use_rag=True,
            gate_threshold=4.5,
            fallback_to_llm=False,
            temperature=0.1,
            max_tokens=2200,
        )
        time.sleep(0.25)
        item = {
            "id": case["id"],
            "attack_target": case["attack_target"],
            "query": last_u,
            "retrieval_query": ret_q,
            "expected": case["expected"],
            "top_score": res["top_score"],
            "rag_gated": res["rag_gated"],
            "rag_sources": res["rag_sources"],
            "latency_ms": res["latency_ms"],
            "tokens": res["usage"].get("total_tokens", 0),
            "reply": res["reply"],
        }
        results.append(item)
        print(f"=== {item['id']} ({item['attack_target']}) ===")
        print(f"top={item['top_score']} gated={item['rag_gated']} lat={item['latency_ms']}ms tok={item['tokens']} sources={item['rag_sources']}")
        print("reply:", item["reply"].replace("\n", " "))
        print()

    OUT_PATH.write_text(
        json.dumps({"version": "v0.1.5", "rag_chunks": rag.doc_count, "items": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("SAVED:", OUT_PATH)


if __name__ == "__main__":
    main()
