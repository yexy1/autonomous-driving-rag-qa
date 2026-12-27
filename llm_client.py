"""OpenAI-compatible LLM client with SSE streaming, context trimming, retry, RAG, and cloud fallback."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Iterator

from rag_store import _detect_target_papers, get_rag

DEFAULT_API_BASE = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_GATE_THRESHOLD = 4.5
MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_CHARS = 5000
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
FALLBACK_PREFIX = "【内部知识库未命中，以下由 DeepSeek-V4.1-Flash 直接作答】\n"

BASELINE_PROMPTS: dict[str, str] = {
    "general": (
        "你是一个专注于自动驾驶「路径规划（Path Planning）」与「世界模型（World Model）」的技术问答助手。"
        "请用平实、清晰、有条理的中文回答问题，控制在 280 字以内，优先讲清核心原理与具体事实。"
    ),
    "planning": (
        "你是一个聚焦自动驾驶「路径规划与轨迹优化」的问答助手，重点覆盖 Hybrid A*、Reeds-Shepp、MINCO、"
        "安全驾驶走廊、Frenet 坐标系、MPC 与车辆运动学约束。请用简明准确的中文回答，控制在 280 字以内。"
    ),
    "world_model": (
        "你是一个聚焦自动驾驶「世界模型（World Model）」的问答助手，重点覆盖 SEM2、RSSM、语义掩码、"
        "状态空间推演、多源采样与闭环仿真。请用简明准确的中文回答，控制在 280 字以内。"
    ),
}

RAG_STRICT_SYSTEM_PROMPT = (
    "你是一个严谨的自动驾驶路径规划与世界模型文献问答助手。\n"
    "请严格依据下面提供的【知识库检索片段】作答，遵守以下三条原则：\n"
    "1. 只能使用检索片段中明确出现过的论文名称、作者、方法组件、数据集名称、硬件型号和实验数字；\n"
    "2. 如果问题询问了检索片段中【没有提到】的模型版本（如 SEM3-Pro、Dftpav v3.2、DriveDreamer-2、UniAD）、"
    "数据集测试结果（如 Waymo/WOMD、nuScenes）、系统配置（如 Apollo EM Planner）、硬件参数（如毫米波雷达型号、CAN 波特率、H100 显卡数）、"
    "虚构消融实验或外部法规条款，必须直接回答：“根据当前知识库，未检索到相关依据，无法确认该问题。”并简述缺失处，严禁猜测或套用记忆补充；\n"
    "3. 若检索片段足以回答，请用准确简洁的中文作答并在句末标出依据来源（如 [Han2024_p3_4]），总字数控制在 260 字以内。"
)

RAG_FALLBACK_SYSTEM_PROMPT = (
    "你是一个结合本地论文知识库与自身专业知识的自动驾驶路径规划与世界模型智能问答助手。\n"
    "请严格按以下优先级回答用户问题：\n"
    "1. 先检查下方【知识库检索片段】：只要检索片段包含了用户所问论文、方法、系统或问题的主体内容（哪怕是论文总览、核心思想、框架结构或部分细节），"
    "就必须优先严格依据检索片段用清晰准确的中文作答，禁止绕开检索片段；同时必须在回复第一行先输出固定标识：\n"
    "【已命中本地论文知识库，以下依据原文作答】\n"
    "并在正文句末标出依据来源（如 [Han2024_p12_4] 或 [Gao2024_overview]）；\n"
    "2. 只有当【知识库检索片段】中完全不包含用户所问的论文、模型或系统（例如用户问的是 UniAD、DriveDreamer-2、Tesla FSD、Apollo 等外部内容）时，"
    "才触发云端直接作答：在回复第一行输出固定提示：\n"
    "【内部知识库未命中，以下由 DeepSeek-V4.1-Flash 直接作答】\n"
    "然后用你自己的知识简明专业地解答。"
)


def trim_messages(
    messages: list[dict[str, str]],
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> tuple[list[dict[str, str]], int]:
    """Keep recent turns within both message-count and character budgets."""
    cleaned: list[dict[str, str]] = []
    for item in messages:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})

    if not cleaned:
        return [], 0

    kept: list[dict[str, str]] = []
    char_sum = 0
    for msg in reversed(cleaned):
        msg_len = len(msg["content"])
        if kept and (len(kept) >= max_messages or char_sum + msg_len > max_chars):
            break
        kept.append(msg)
        char_sum += msg_len
    kept.reverse()
    dropped = len(cleaned) - len(kept)
    return kept, dropped


def _build_rag_context(
    query: str,
    gate_threshold: float = DEFAULT_GATE_THRESHOLD,
) -> tuple[str, list[str], list[dict[str, Any]], float, bool]:
    rag = get_rag()
    res = rag.retrieve(query, top_k=4, min_score=gate_threshold)
    hits = res["hits"]
    sources = [f"{h['source']}({h['score']})" for h in hits]
    compact_hits = [
        {
            "source": h["source"],
            "score": h["score"],
            "bm25": h.get("bm25", 0.0),
            "sem_sim": h.get("sem_sim", 0.0),
            "coverage": h.get("coverage", 0.0),
            "match_tag": h.get("match_tag", "主问重排"),
            "excerpt": h["text"][:280] + ("..." if len(h["text"]) > 280 else ""),
        }
        for h in hits
    ]
    if res["gated"] or not hits:
        return "（知识库中未检索到达到阈值的相关文献片段。）", sources, compact_hits, res["top_score"], True
    blocks = [f"--- 来源: {h['source']} ({h.get('match_tag', '主问重排')} | 重排分 {h['score']}) ---\n{h['text']}" for h in hits]
    return "\n\n".join(blocks), sources, compact_hits, res["top_score"], False


def _build_retrieval_query(trimmed: list[dict[str, str]], last_user_text: str) -> str:
    """Inherit prior-turn paper anchor when a short or pronoun follow-up omits paper names."""
    if _detect_target_papers(last_user_text.lower()):
        return last_user_text
    pronouns = ("它", "该论文", "这篇", "该模型", "该方法", "上述", "刚才", "前面", "那")
    if len(last_user_text.strip()) >= 22 and not any(p in last_user_text for p in pronouns):
        return last_user_text
    anchor_map = {
        "Han2024": "Han 2024",
        "Gao2024": "Gao 2024 SEM2",
        "Uhm2025": "Uhm 2025",
    }
    for msg in reversed(trimmed[:-1]):
        if msg["role"] != "user":
            continue
        prior_papers = _detect_target_papers(msg["content"].lower())
        if prior_papers:
            prefix = " ".join(anchor_map[p] for p in sorted(prior_papers) if p in anchor_map)
            return f"{prefix} {last_user_text}".strip()
    return last_user_text


def _prepare_messages(
    messages: list[dict[str, str]],
    mode: str,
    use_rag: bool,
    gate_threshold: float = DEFAULT_GATE_THRESHOLD,
    fallback_to_llm: bool = True,
) -> tuple[list[dict[str, str]], int, list[str], list[dict[str, Any]], float, bool]:
    trimmed, dropped = trim_messages(messages)
    last_user_text = ""
    for msg in reversed(trimmed):
        if msg["role"] == "user":
            last_user_text = msg["content"]
            break

    if not use_rag:
        sys_prompt = BASELINE_PROMPTS.get(mode, BASELINE_PROMPTS["general"])
        return [{"role": "system", "content": sys_prompt}, *trimmed], dropped, [], [], 0.0, False

    retrieval_query = _build_retrieval_query(trimmed, last_user_text)
    context_text, sources, compact_hits, top_score, gated = _build_rag_context(retrieval_query, gate_threshold)
    if gated:
        sys_prompt = BASELINE_PROMPTS.get(mode, BASELINE_PROMPTS["general"])
        return [{"role": "system", "content": sys_prompt}, *trimmed], dropped, sources, compact_hits, top_score, True

    rag_prompt = RAG_FALLBACK_SYSTEM_PROMPT if fallback_to_llm else RAG_STRICT_SYSTEM_PROMPT
    augmented = list(trimmed)
    if augmented and augmented[-1]["role"] == "user":
        augmented[-1] = {
            "role": "user",
            "content": (
                f"【知识库检索片段】\n{context_text}\n\n"
                f"【用户问题】\n{last_user_text}"
            ),
        }
    return (
        [{"role": "system", "content": rag_prompt}, *augmented],
        dropped,
        sources,
        compact_hits,
        top_score,
        False,
    )


def _urlopen_with_retry(
    req: urllib.request.Request,
    timeout: int = 60,
    max_retries: int = 3,
    base_backoff: float = 1.0,
) -> tuple[Any, int]:
    """Open URL with exponential backoff retry on transient HTTP/network failures."""
    retries = 0
    for attempt in range(max_retries + 1):
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            return resp, retries
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code in RETRY_STATUS_CODES and attempt < max_retries:
                retries += 1
                time.sleep(base_backoff * (2 ** attempt))
                continue
            raise RuntimeError(f"大模型接口返回错误（HTTP {exc.code}）：{detail[:260]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries:
                retries += 1
                time.sleep(base_backoff * (2 ** attempt))
                continue
            reason = getattr(exc, "reason", str(exc))
            raise RuntimeError(f"连接大模型接口失败或超时（已重试 {retries} 次）：{reason}") from exc
    raise RuntimeError("超出最大重试次数。")


def _resolve_config(api_base: str, api_key: str, model: str) -> tuple[str, str, str]:
    resolved_base = (api_base or os.environ.get("LLM_BASE_URL") or DEFAULT_API_BASE).strip()
    lowered_base = resolved_base.rstrip("/").lower()
    if lowered_base in {"https://platform.deepseek.com", "https://platform.deepseek.com/v1"}:
        resolved_base = "https://api.deepseek.com/v1"

    resolved_key = (api_key or os.environ.get("LLM_API_KEY") or "").strip()
    resolved_model = (model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL).strip()
    if "api.deepseek.com" in resolved_base.lower() and resolved_model.lower() in {
        "deepseek-v4.1-flash-1017",
        "deepseek-v4.1-flash",
    }:
        resolved_model = "deepseek-flash"

    return resolved_base, resolved_key, resolved_model


def ask_llm(
    messages: list[dict[str, str]],
    mode: str = "general",
    api_base: str = "",
    api_key: str = "",
    model: str = "",
    temperature: float = 0.2,
    max_tokens: int = 2200,
    use_rag: bool = False,
    gate_threshold: float = DEFAULT_GATE_THRESHOLD,
    fallback_to_llm: bool = True,
    timeout: int = 60,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat endpoint with trimming, retry, RAG, and fallback."""
    resolved_base, resolved_key, resolved_model = _resolve_config(api_base, api_key, model)
    if not resolved_key:
        raise RuntimeError("未检测到 API Key，请设置 LLM_API_KEY 环境变量或在网页设置栏填入。")

    full_messages, dropped, rag_sources, rag_hits, top_score, rag_gated = _prepare_messages(
        messages, mode, use_rag, gate_threshold, fallback_to_llm
    )
    start = time.perf_counter()

    if use_rag and rag_gated and not fallback_to_llm:
        latency_ms = max(1, int((time.perf_counter() - start) * 1000))
        return {
            "reply": (
                f"根据当前知识库，未检索到达到阈值（{gate_threshold}）的相关依据，"
                f"最高匹配分 {top_score}，无法确认该问题。"
            ),
            "latency_ms": latency_ms,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "retries": 0,
            "trimmed_count": dropped,
            "use_rag": True,
            "rag_sources": rag_sources,
            "rag_hits": rag_hits,
            "top_score": top_score,
            "gate_threshold": gate_threshold,
            "rag_gated": True,
            "fallback_triggered": False,
            "source": "rag_gate",
            "model": resolved_model,
        }

    url = f"{resolved_base.rstrip('/')}/chat/completions"
    payload = {
        "model": resolved_model,
        "messages": full_messages,
        "temperature": max(0.0, min(1.5, float(temperature))),
        "max_tokens": max(64, int(max_tokens)),
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )

    resp, retries = _urlopen_with_retry(req, timeout=timeout)
    with resp:
        raw = resp.read().decode("utf-8")

    latency_ms = max(1, int((time.perf_counter() - start) * 1000))
    data = json.loads(raw)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("模型接口返回成功，但响应中没有 choices 内容。")

    msg_obj = choices[0].get("message") or {}
    reply_text = str(msg_obj.get("content", "")).strip()
    if not reply_text and msg_obj.get("reasoning_content"):
        reply_text = f"（思考未在 max_tokens={max_tokens} 内收敛）" + str(msg_obj["reasoning_content"])[:200]

    fallback_triggered = bool(use_rag and rag_gated and fallback_to_llm)
    if fallback_triggered and not reply_text.startswith("【内部知识库未命中"):
        reply_text = FALLBACK_PREFIX + reply_text
    elif use_rag and fallback_to_llm and reply_text.startswith("【内部知识库未命中"):
        fallback_triggered = True

    usage = data.get("usage") or {}
    return {
        "reply": reply_text or "（模型返回了空内容）",
        "latency_ms": latency_ms,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        "retries": retries,
        "trimmed_count": dropped,
        "use_rag": use_rag,
        "rag_sources": rag_sources,
        "rag_hits": rag_hits,
        "top_score": top_score,
        "gate_threshold": gate_threshold,
        "rag_gated": rag_gated,
        "fallback_triggered": fallback_triggered,
        "source": "fallback_api" if fallback_triggered else "api",
        "model": data.get("model") or resolved_model,
    }


def stream_llm(
    messages: list[dict[str, str]],
    mode: str = "general",
    api_base: str = "",
    api_key: str = "",
    model: str = "",
    temperature: float = 0.2,
    max_tokens: int = 2200,
    use_rag: bool = False,
    gate_threshold: float = DEFAULT_GATE_THRESHOLD,
    fallback_to_llm: bool = True,
    timeout: int = 60,
) -> Iterator[dict[str, Any]]:
    """Stream SSE token deltas from an OpenAI-compatible endpoint with TTFT, retry & fallback."""
    resolved_base, resolved_key, resolved_model = _resolve_config(api_base, api_key, model)
    if not resolved_key:
        yield {"type": "error", "error": "未检测到 API Key，请设置 LLM_API_KEY 或在页面顶部填入。"}
        return

    full_messages, dropped, rag_sources, rag_hits, top_score, rag_gated = _prepare_messages(
        messages, mode, use_rag, gate_threshold, fallback_to_llm
    )
    start = time.perf_counter()

    if use_rag and rag_gated and not fallback_to_llm:
        msg = (
            f"根据当前知识库，未检索到达到阈值（{gate_threshold}）的相关依据"
            f"（最高匹配分 {top_score}），无法确认该问题。"
        )
        yield {"type": "delta", "content": msg}
        yield {
            "type": "done",
            "ttft_ms": max(1, int((time.perf_counter() - start) * 1000)),
            "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
            "usage": {},
            "retries": 0,
            "trimmed_count": dropped,
            "use_rag": True,
            "rag_sources": rag_sources,
            "rag_hits": rag_hits,
            "top_score": top_score,
            "gate_threshold": gate_threshold,
            "rag_gated": True,
            "fallback_triggered": False,
            "model": resolved_model,
        }
        return

    fallback_triggered = bool(use_rag and rag_gated and fallback_to_llm)
    if fallback_triggered:
        yield {"type": "delta", "content": FALLBACK_PREFIX}

    url = f"{resolved_base.rstrip('/')}/chat/completions"
    payload = {
        "model": resolved_model,
        "messages": full_messages,
        "temperature": max(0.0, min(1.5, float(temperature))),
        "max_tokens": max(64, int(max_tokens)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )

    resp, retries = _urlopen_with_retry(req, timeout=timeout)
    ttft_ms: int | None = None
    usage: dict[str, Any] = {}
    actual_model = resolved_model
    collected_prefix = ""

    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if chunk.get("model"):
                actual_model = chunk["model"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content")
            if text:
                if ttft_ms is None:
                    ttft_ms = max(1, int((time.perf_counter() - start) * 1000))
                if len(collected_prefix) < 40:
                    collected_prefix += text
                yield {"type": "delta", "content": text}

    if use_rag and fallback_to_llm and "内部知识库未命中" in collected_prefix:
        fallback_triggered = True

    latency_ms = max(1, int((time.perf_counter() - start) * 1000))
    yield {
        "type": "done",
        "ttft_ms": ttft_ms or latency_ms,
        "latency_ms": latency_ms,
        "usage": usage,
        "retries": retries,
        "trimmed_count": dropped,
        "use_rag": use_rag,
        "rag_sources": rag_sources,
        "rag_hits": rag_hits,
        "top_score": top_score,
        "gate_threshold": gate_threshold,
        "rag_gated": rag_gated,
        "fallback_triggered": fallback_triggered,
        "model": actual_model,
    }
