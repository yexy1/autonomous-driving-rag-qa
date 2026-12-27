"""One-click offline + optional live verification suite for AD-QA Prototype v0.1.5."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from rag_store import get_rag

BASE_DIR = Path(__file__).resolve().parent
DATASET_V2 = BASE_DIR / "eval_dataset_v2.json"
PARAPHRASE_V4 = BASE_DIR / "eval_paraphrase_v4.json"

A_KEYWORD_CHECKS: dict[str, list[str]] = {
    "A01": ["reeds", "shepp"],
    "A02": ["rear", "center"],
    "A03": ["obtpap", "dl-iaps", "h-obca", "teb"],
    "A04": ["40m", "tda4", "qnx", "lidar"],
    "A05": ["corridor", "signed distance"],
    "A06": ["maps", "routing", "surrounding", "ego"],
    "A07": ["collision", "outlane"],
    "A08": ["79.7", "51.0"],
    "A09": ["wet sunset", "hard rain noon", "salt-pepper", "32 gaussian", "one-hot"],
    "A10": ["context relevance", "factual accuracy", "hallucination"],
    "A11": ["0.25", "2m/s", "0.5m/s"],
    "A12": ["16.61", "380.52"],
    "A13": ["straight line", "3.3", "29.0"],
    "A14": ["fc", "categorical"],
    "A15": ["50", "1.53"],
}


def verify_offline() -> bool:
    print("=== [1/4] 知识库切片、结构化表格与 LSA 混合检索校验 ===")
    rag = get_rag()
    print(f"总切片数: {rag.doc_count} | 结构化重建表格数: {rag.structured_tables_count} | LSA 语义索引启用: {rag.has_lsa}")
    assert rag.structured_tables_count == 6, f"Expected 6 structured tables, got {rag.structured_tables_count}"
    assert rag.has_lsa, "LSA index must be active when scikit-learn is available"

    ds = json.loads(DATASET_V2.read_text(encoding="utf-8"))
    a_pass = 0
    b_gated = []
    for item in ds:
        qid = item["id"]
        res = rag.retrieve(item["question"], top_k=4, min_score=4.5)
        blob = "\n".join(h["text"].lower() for h in res["hits"])
        if qid.startswith("A"):
            missing = [kw for kw in A_KEYWORD_CHECKS[qid] if kw not in blob]
            ok = (not res["gated"]) and (not missing)
            if ok:
                a_pass += 1
            else:
                print(f"  [FAIL] {qid}: top={res['top_score']} gated={res['gated']} missing={missing}")
        else:
            if res["gated"]:
                b_gated.append(qid)
    print(f"30题离线召回通过率: A类 {a_pass}/15 | B类门控直拦 {len(b_gated)}/15 ({b_gated})")

    print("\n=== [2/4] 无提示词纯中文意译 8 题鲁棒性离线召回校验 ===")
    ps = json.loads(PARAPHRASE_V4.read_text(encoding="utf-8"))
    p_pass = 0
    for item in ps:
        qid = item["id"]
        res = rag.retrieve(item["question"], top_k=4, min_score=4.5)
        blob = "\n".join(h["text"].lower() for h in res["hits"])
        missing = [kw for kw in item["required_keywords"] if kw not in blob]
        ok = (not res["gated"]) and (not missing)
        if ok:
            p_pass += 1
            print(f"  [PASS] {qid}: top={res['top_score']:6.3f} | hits={[h['source'] for h in res['hits']]}")
        else:
            print(f"  [FAIL] {qid}: top={res['top_score']:6.3f} gated={res['gated']} missing={missing} | hits={[h['source'] for h in res['hits']]}")

    print("\n=== [3/4] 多轮指代继承检索校验 ===")
    from llm_client import _build_retrieval_query

    mt1 = _build_retrieval_query(
        [{"role": "user", "content": "Han 等 (2024) 实车外扩了多少米？"}, {"role": "user", "content": "它对比了哪几个已有方法？"}],
        "它对比了哪几个已有方法？",
    )
    res_mt1 = rag.retrieve(mt1, top_k=4, min_score=4.5)
    ok_mt1 = (not res_mt1["gated"]) and any("obtpap" in h["text"].lower() for h in res_mt1["hits"])

    mt2 = _build_retrieval_query(
        [{"role": "user", "content": "Gao 等 (2024) SEM2 的语义掩码有哪四类？"}, {"role": "user", "content": "它在交叉路口为何没测 SAC？"}],
        "它在交叉路口为何没测 SAC？",
    )
    res_mt2 = rag.retrieve(mt2, top_k=4, min_score=4.5)
    ok_mt2 = (not res_mt2["gated"]) and any("straight line" in h["text"].lower() for h in res_mt2["hits"])
    print(f"  [Han指代继承] {mt1} -> ok={ok_mt1} top={res_mt1['top_score']}")
    print(f"  [Gao指代继承] {mt2} -> ok={ok_mt2} top={res_mt2['top_score']}")

    print("\n=== [4/4] 本地 HTTP 服务与 /api/health 元信息校验 ===")
    srv = subprocess.Popen(
        [sys.executable, str(BASE_DIR / "app.py"), "--host", "127.0.0.1", "--port", "8791"],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    health_ok = False
    try:
        for _ in range(40):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8791/api/health", timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    print("  /api/health:", payload)
                    health_ok = (
                        payload.get("status") == "ok"
                        and payload.get("chunks") == rag.doc_count
                        and payload.get("structured_tables") == 6
                        and payload.get("has_lsa") is True
                    )
                    break
            except Exception:
                time.sleep(0.25)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except Exception:
            srv.kill()

    all_good = (a_pass == 15) and (p_pass == len(ps)) and ok_mt1 and ok_mt2 and health_ok
    print(f"\n离线一键校验结论: {'ALL PASSED' if all_good else 'NEEDS ATTENTION'}")
    return all_good


def verify_live() -> None:
    if not os.environ.get("LLM_API_KEY"):
        raise RuntimeError("运行 --live 需要先设置 LLM_API_KEY 环境变量。")
    from llm_client import ask_llm

    print("\n=== [LIVE] 三模式（直接问 / 严格门控 RAG / RAG+库外回退）实测 ===")
    live_cases = [
        ("baseline", "高飞团队在仿真实验里一共比较了哪几种已有规划算法？", False, False),
        ("rag_strict_table", "Han 等人实车试验记录里的平均前行车速和最大前行车速分别是多少？", True, False),
        ("rag_strict_paraphrase", "SEM2 在十字路口评测中为何省略了 SAC 算法？SEM2 与 DreamerV2 的撞车比例各是多少？", True, False),
        ("rag_strict_oov", "2025 年发布的 SEM3-Pro 世界模型在 nuScenes 验证集上的 3 秒规划平均 L2 误差是多少？", True, False),
        ("rag_fallback_oov", "UniAD 在 nuScenes 验证集上 1s、2s、3s 的规划 L2 误差和平均碰撞率是多少？", True, True),
    ]
    for tag, q, use_rag, fb in live_cases:
        res = ask_llm(
            messages=[{"role": "user", "content": q}],
            mode="general",
            use_rag=use_rag,
            gate_threshold=4.5,
            fallback_to_llm=fb,
            temperature=0.1,
            max_tokens=2200,
        )
        print(f"  [{tag}] lat={res['latency_ms']}ms top={res['top_score']} fb_trig={res['fallback_triggered']}")
        print("   reply:", res["reply"].replace("\n", " ")[:200])


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.1 一键校验评测脚本")
    parser.add_argument("--live", action="store_true", help="联网运行 DeepSeek API 三模式真实问答抽测")
    args = parser.parse_args()

    ok = verify_offline()
    if args.live:
        verify_live()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
