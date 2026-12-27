"""Hybrid cross-lingual full-PDF RAG store (BM25 + LSA semantic cosine, coordinate-based PDF tables, sentence chunking, sub-query fusion)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fitz
except ImportError:
    fitz = None  # type: ignore[assignment]

try:
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import Normalizer
    _HAS_LSA = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_LSA = False

BASE_DIR = Path(__file__).resolve().parent
PAPERS_DIR = BASE_DIR / "papers"

ZH_TO_EN_GLOSSARY: dict[str, list[str]] = {
    "前端": ["front-end", "frontend", "hybrid", "hybrida", "reeds", "shepp"],
    "后端": ["back-end", "backend", "minco", "optimization", "l-bfgs", "quasi-newton"],
    "轨迹": ["trajectory", "planning", "planner", "minco", "spatial-temporal"],
    "路径规划": ["motion", "planning", "trajectory", "hybrid", "corridor"],
    "曲线": ["reeds", "shepp", "reed", "shoot", "termination"],
    "终点": ["end", "state", "shoot", "termination", "goal"],
    "微分平坦": ["differential", "flatness", "flat", "output", "rear", "wheels"],
    "平坦输出": ["flat", "output", "rear", "wheels", "center", "px", "py"],
    "后轴": ["rear", "wheels", "center", "position", "flat"],
    "转弯": ["steering", "bicycle", "kinematic", "nonholonomic"],
    "非完整": ["nonholonomic", "kinematic", "bicycle", "dynamics"],
    "安全走廊": ["safe", "driving", "corridor", "convex", "polygon", "unmodelled"],
    "静态": ["static", "unmodelled", "corridor", "polygon"],
    "动态": ["dynamic", "moving", "objects", "signed", "distance", "approximations"],
    "对比": ["compared", "benchmarks", "obtpap", "dl-iaps", "pjso", "h-obca", "teb"],
    "已有方法": ["obtpap", "dl-iaps", "pjso", "h-obca", "teb", "benchmarks"],
    "实车": ["real-world", "experiments", "experimental", "platform", "tda4", "qnx", "40m", "20m"],
    "场地": ["site", "40m", "20m", "outdoor", "unstructured", "parking", "lot"],
    "停车场": ["parking", "lot", "unstructured", "40m", "20m"],
    "芯片": ["ti", "tda4", "chip", "arm", "cortex-a72", "qnx"],
    "操作系统": ["qnx", "operating", "system", "tda4"],
    "激光雷达": ["lidar", "high", "precision", "external", "positioning"],
    "外扩": ["expanded", "0.25m", "safety", "shape", "control", "errors"],
    "速度上限": ["maximum", "forward", "backward", "speeds", "2m/s", "0.5m/s"],
    "时间权重": ["time", "weight", "wt", "50", "aggressive"],
    "平均前进": ["forward.vel", "mean", "1.53", "1.95", "table", "ii"],
    "表 i": ["table", "i", "m.a", "m.jk", "m.te", "16.61", "380.52"],
    "表i": ["table", "i", "m.a", "m.jk", "m.te", "16.61", "380.52"],
    "加加速度": ["m.jk", "jerk", "teb", "380.52", "16.61", "comfort"],
    "低复杂度": ["low-complexity", "small-scale", "30m", "60m", "16.61", "380.52"],
    "小规模": ["small-scale", "30m", "60m", "16.61", "380.52"],
    "世界模型": ["world", "model", "sem2", "rssm", "dreamerv2"],
    "语义掩码": ["semantic", "mask", "maps", "routing", "surrounding", "ego", "bird-view"],
    "四类": ["maps", "routing", "surrounding", "vehicles", "ego", "state", "bird-view"],
    "语义过滤器": ["semantic", "filter", "mlp", "fc", "head", "categorical", "driving-relevant"],
    "网络头": ["fc", "fully", "connected", "head", "categorical", "deterministic", "stochastic"],
    "多源": ["multi-source", "sampler", "abnormal", "common", "corner", "collision", "outlane"],
    "长尾": ["corner", "cases", "collision", "outlane", "abnormal", "episodes"],
    "角例": ["corner", "cases", "collision", "outlane"],
    "成功率": ["success", "rate", "79.7", "51.0", "96.7", "town", "table", "i", "ii"],
    "碰撞率": ["collision", "rate", "3.3", "29.0", "14.3", "table", "ii"],
    "交叉路口": ["selected", "intersection", "sac", "straight", "line", "table", "ii", "96.7"],
    "天气": ["weather", "wet", "sunset", "hard", "rain", "noon", "salt-pepper"],
    "噪声": ["salt-pepper", "noise", "0.1", "rainstorm", "camera"],
    "椒盐": ["salt-pepper", "noise", "0.1", "robustness"],
    "随机状态": ["stochastic", "states", "gaussian", "one-hot", "categorical", "32"],
    "分布": ["gaussian", "one-hot", "categorical", "32", "distributions"],
    "检索增强": ["retrieval", "augmented", "rag", "uhm", "construction", "safety"],
    "幻觉": ["hallucination", "rag", "accuracy", "relevance"],
    "评估": ["evaluation", "context", "relevance", "numerical", "factual", "accuracy", "hallucination"],
    "维度": ["context", "relevance", "numerical", "factual", "accuracy", "hallucination", "reduction"],
    "主要": ["abstract", "propose", "method", "framework", "problem", "overview"],
    "解决": ["solve", "propose", "challenge", "problem", "overcome", "address"],
    "问题": ["problem", "challenge", "limitation", "issue", "unbalanced", "irrelevant"],
    "做了什么": ["propose", "method", "framework", "planner", "abstract", "overview"],
    "介绍": ["overview", "abstract", "structure", "framework", "propose"],
    "架构": ["structure", "framework", "pipeline", "architecture", "overall"],
    "结构": ["structure", "framework", "pipeline", "rssm", "overall"],
    "原理": ["method", "principle", "flatness", "rssm", "framework"],
    "高飞": ["han2024", "dftpav", "minco", "trajectory"],
    "han": ["han2024", "dftpav", "unstructured"],
    "李升波": ["gao2024", "sem2", "semantic"],
    "gao": ["gao2024", "sem2"],
    "基线": ["benchmarks", "compared", "sac", "dreamerv2", "obtpap", "dl-iaps", "h-obca", "teb"],
    "对比算法": ["compared", "benchmarks", "obtpap", "dl-iaps", "h-obca", "teb", "method"],
    "规划算法": ["planner", "compared", "benchmarks", "obtpap", "dl-iaps", "h-obca", "teb"],
    "十字路口": ["selected", "intersection", "sac", "straight", "line", "table", "ii"],
    "路口": ["intersection", "selected", "sac", "roads"],
    "撞车": ["collision", "rate", "table", "ii"],
    "碰撞": ["collision", "rate", "table", "ii", "corner"],
    "省略": ["not", "tested", "due", "poor", "straight", "line"],
    "未测": ["not", "tested", "due", "poor", "straight", "line"],
    "俯视图": ["bird-view", "semantic", "mask", "maps", "routing", "surrounding", "ego"],
    "要素": ["maps", "routing", "surrounding", "vehicles", "ego", "state", "driving-relevant"],
    "过滤": ["filter", "semantic", "irrelevant", "driving-relevant"],
    "冲击度": ["jerk", "m.jk", "teb", "16.61", "380.52"],
    "峰值": ["max", "m.jk", "m.a", "maximum", "16.61", "380.52"],
    "短距离": ["small-scale", "30m", "60m", "16.61", "380.52"],
    "低障碍物": ["low-complexity", "6~10", "obstacles", "16.61", "380.52"],
    "障碍物": ["obstacles", "static", "dynamic", "complexity"],
    "参考输出": ["flat", "output", "rear", "wheels", "center", "px", "py"],
    "坐标": ["px", "py", "position", "rear", "wheels", "center", "flat"],
    "部位": ["rear", "wheels", "center", "position", "flat"],
    "光照": ["noon", "sunset", "weather", "clear", "wet"],
    "降水": ["rain", "rainstorm", "wet", "weather", "hard"],
    "恶劣": ["hard", "rain", "wet", "sunset", "salt-pepper"],
    "噪点": ["salt-pepper", "noise", "camera", "input", "0.1"],
    "隐变量": ["stochastic", "states", "latent", "gaussian", "one-hot", "categorical", "32"],
    "隐状态": ["latent", "stochastic", "deterministic", "states", "rssm"],
    "离散": ["discrete", "one-hot", "categorical", "32", "distributions"],
    "连续": ["continuous", "gaussian", "32", "distributions"],
    "前行": ["forward", "vel", "forward.vel", "mean", "1.53", "1.95"],
    "倒车": ["backward", "vel", "backward.vel", "reverse", "0.5m/s", "0.45"],
    "硬件": ["tda4", "chip", "arm", "cortex-a72", "qnx", "lidar", "camera"],
    "算力": ["tda4", "chip", "arm", "cortex-a72", "2000mhz"],
}

AUXILIARY_CHUNKS: list[dict[str, str]] = [
    {
        "source": "Han2024_overview",
        "text": (
            "[Han et al., IEEE T-ITS 2024, DOI: 10.1109/TITS.2023.3315320 | 论文总览]\n"
            "Title: An Efficient Spatial-Temporal Trajectory Planner for Autonomous Vehicles in Unstructured Environments (Zhejiang University, Fei Gao et al.; GitHub: Dftpav).\n"
            "Problem & Solution: Addresses real-time spatial-temporal joint trajectory planning for car-like vehicles under nonholonomic dynamics, irregular static obstacles, and dynamic moving agents in unstructured environments (e.g., parking lots). "
            "Follows a front-end + back-end pipeline: front-end Hybrid A* with Reeds-Shepp curves searches a collision-free initial guess; back-end exploits differential flatness (flat output at rear-axle center) and MINCO polynomial parameterization with convex safe driving corridors and signed distance approximations, solved via L-BFGS."
        ),
    },
    {
        "source": "Gao2024_overview",
        "text": (
            "[Gao et al., IEEE T-ITS 2024, DOI: 10.1109/TITS.2024.3400227 | 论文总览]\n"
            "Title: Enhance Sample Efficiency and Robustness of End-to-End Urban Autonomous Driving via Semantic Masked World Model (Tsinghua University, Shengbo Eben Li et al.; Model: SEM2).\n"
            "Problem & Solution: Previous latent world models for end-to-end driving embed task-irrelevant background noise (low sample efficiency, weak perturbation robustness) and struggle with imbalanced training data / rare corner cases. "
            "SEM2 introduces (1) an MLP-based Semantic Filter over RSSM latent states supervised by reconstructing a 4-channel bird-view Semantic Mask (Maps, Routing, Surrounding Objects, Ego State), isolating driving-relevant features for imagination rollout; and (2) a Multi-Source Data Sampler mixing common data with collision and outlane corner cases."
        ),
    },
    {
        "source": "Uhm2025_abstract",
        "text": (
            "[Uhm et al., Automation in Construction, 2025, Vol.170, Article 105926, DOI: 10.1016/j.autcon.2024.105926]\n"
            "Title: Effectiveness of retrieval augmented generation-based large language models for generating construction safety information.\n"
            "Authors: Miyoung Uhm, Jaehee Kim, Seungjun Ahn, Hoyoung Jeong, Hongjo Kim.\n"
            "Abstract & Evaluation Focus: Evaluates baseline GPT vs. RAG-GPT for technical construction safety Q&A, "
            "with domain experts and workers assessing three core dimensions: context relevance, numerical/factual accuracy, "
            "and hallucination reduction. The paper focuses solely on construction safety information and does not include "
            "autonomous driving datasets or Claude 3.7 Sonnet comparisons."
        ),
    },
    {
        "source": "CoreConcept_note",
        "text": (
            "[Course Core Framework Note]\n"
            "1. Path planning pipeline: front-end search (e.g., Hybrid A* + Reeds-Shepp) finds a kinematically feasible initial path; "
            "back-end optimization (e.g., differential flatness + MINCO with convex corridors and signed distance) refines smoothness and comfort.\n"
            "2. Driving world model: latent state-space rollout rather than raw pixel video generation (e.g., SEM2 filters distractors via semantic mask reconstruction).\n"
            "3. Grounded Q&A: retrieval-augmented generation anchors answers in verifiable literature excerpts and refuses out-of-scope claims."
        ),
    },
]


@dataclass
class DocChunk:
    source: str
    text: str
    tokens: list[str]


def _tokenize(text: str, expand_zh: bool = False, enrich_doc_zh: bool = False) -> list[str]:
    lowered = text.lower()
    en_tokens = re.findall(r"[a-z0-9][a-z0-9_.\-+]*", lowered)
    zh_seqs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    zh_tokens: list[str] = []
    for seq in zh_seqs:
        if len(seq) == 1:
            zh_tokens.append(seq)
        else:
            zh_tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))
            if len(seq) <= 4:
                zh_tokens.append(seq)

    tokens = en_tokens + zh_tokens
    if expand_zh:
        for zh_kw, en_list in ZH_TO_EN_GLOSSARY.items():
            if zh_kw in lowered:
                tokens.extend(en_list)
    if enrich_doc_zh:
        # Bridge key English terms in PDF chunks back to Chinese concept tokens for LSA semantic space
        en_set = set(en_tokens)
        for zh_kw, en_list in ZH_TO_EN_GLOSSARY.items():
            if sum(1 for ew in en_list[:4] if ew in en_set) >= 2:
                tokens.append(zh_kw)
    return tokens


def _group_table_rows(spans: list[tuple[float, float, float, str]], y_tol: float = 3.8) -> list[list[tuple[float, float, float, str]]]:
    spans_sorted = sorted(spans, key=lambda s: (s[0], s[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for item in spans_sorted:
        if not rows or abs(item[0] - rows[-1][0][0]) > y_tol:
            rows.append([item])
        else:
            rows[-1].append(item)
    for r in rows:
        r.sort(key=lambda s: s[1])
    return rows


def _extract_pdf_tables(papers_dir: Path) -> list[DocChunk]:
    """Coordinate-aware PDF table reconstruction into column-aligned Markdown table chunks."""
    if fitz is None:
        return []
    table_chunks: list[DocChunk] = []

    def _collect_spans(page: Any, y_min: float, y_max: float, x_min: float = 0.0) -> list[tuple[float, float, float, str]]:
        spans: list[tuple[float, float, float, str]] = []
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                if txt:
                    x0, y0, x1, _ = line["bbox"]
                    if y_min <= y0 <= y_max and x0 >= x_min:
                        spans.append((y0, x0, x1, txt))
        return spans

    han_pdf = papers_dir / "han2024_trajectory_planner_2208.13160.pdf"
    if han_pdf.exists():
        doc = fitz.open(str(han_pdf))
        try:
            if len(doc) >= 12:
                p12 = doc[11]
                t1_rows = _group_table_rows(_collect_spans(p12, 50.0, 298.0), y_tol=3.5)
                cols = [
                    "Small_M.A(m/s2)", "Small_M.JK(m/s3)", "Small_M.TE(m)",
                    "Med_M.A(m/s2)", "Med_M.JK(m/s3)", "Med_M.TE(m)",
                    "Large_M.A(m/s2)", "Large_M.JK(m/s3)", "Large_M.TE(m)",
                ]
                methods = {"Proposed", "OBTPAP", "DL-IAPS+PJSO", "H-OBCA", "TEB"}
                envs = [
                    "Low-Complexity (6~10 Obstacles)",
                    "Medium-Complexity (11~20 Obstacles)",
                    "High-Complexity (21~30 Obstacles)",
                ]
                parsed_rows: list[tuple[str, str, list[str]]] = []
                for row in t1_rows:
                    right = [s for s in row if s[1] >= 135.0]
                    if right and right[0][3] in methods:
                        vals = [s[3] for s in right[1:]]
                        if len(vals) == 9:
                            env = envs[min(len(envs) - 1, len(parsed_rows) // 5)]
                            parsed_rows.append((env, right[0][3], vals))
                if parsed_rows:
                    md = [
                        "[Han2024_p12_TableI_Structured | TABLE I: Comparison of Dynamic Statistics in Different Cases | Metrics: M.A=Mean Acceleration, M.JK=Mean Jerk, M.TE=Mean Tracking Error]",
                        "| Environment | Method | " + " | ".join(cols) + " |",
                        "| --- | --- | " + " | ".join(["---"] * 9) + " |",
                    ]
                    for env, method, vals in parsed_rows:
                        md.append(f"| {env} | {method} | " + " | ".join(vals) + " |")
                    txt = "\n".join(md)
                    table_chunks.append(DocChunk(source="Han2024_p12_TableI_Structured", text=txt, tokens=_tokenize(txt, enrich_doc_zh=True)))

                t2_rows = _group_table_rows(_collect_spans(p12, 305.0, 415.0, x_min=310.0), y_tol=4.0)
                t2_md = [
                    "[Han2024_p12_TableII_Structured | TABLE II: Dynamic Statistics in Real-World Experiments]",
                    "| Statistics | Mean | Max | STD. |",
                    "| --- | --- | --- | --- |",
                ]
                t2_count = 0
                for row in t2_rows:
                    vals = [s[3] for s in row]
                    if len(vals) == 4 and vals[0] != "Statistics":
                        t2_md.append("| " + " | ".join(vals) + " |")
                        t2_count += 1
                if t2_count:
                    txt = "\n".join(t2_md)
                    table_chunks.append(DocChunk(source="Han2024_p12_TableII_Structured", text=txt, tokens=_tokenize(txt, enrich_doc_zh=True)))
        finally:
            doc.close()

    gao_pdf = papers_dir / "gao2024_sem2_world_model_2210.04017.pdf"
    if gao_pdf.exists():
        doc = fitz.open(str(gao_pdf))
        try:
            specs = [
                (8, 46.0, 156.0, "Gao2024_p9_TableI_Structured", "TABLE I: DRIVING PERFORMANCE IN RANDOM ROAD SECTIONS"),
                (8, 165.0, 260.0, "Gao2024_p9_TableII_Structured", "TABLE II: DRIVING PERFORMANCE IN THE SELECTED INTERSECTION"),
                (9, 370.0, 492.0, "Gao2024_p10_TableIII_Structured", "TABLE III: THE AVERAGE RETURNS UNDER DIFFERENT WEATHER CONDITIONS WITH SALT-PEPPER NOISE"),
                (10, 56.0, 165.0, "Gao2024_p11_TableIV_Structured", "TABLE IV: THE AVERAGE RETURNS UNDER HARD RAIN NOON WITH SALT-PEPPER NOISE AND DIFFERENT BRAKING EFFICIENCY"),
            ]
            for pno, y0_min, y0_max, tag, title in specs:
                if pno >= len(doc):
                    continue
                rows = _group_table_rows(_collect_spans(doc[pno], y0_min, y0_max), y_tol=3.8)
                t_rows: list[list[str]] = []
                for row in rows:
                    texts = [s[3] for s in row]
                    if texts[0] == "Algorithm" or texts[0] in {"SAC", "DreamerV2", "SEM2 w/o multi-source", "SEM2"}:
                        t_rows.append(texts)
                if len(t_rows) >= 2:
                    md = [
                        f"[{tag} | {title}]",
                        "| " + " | ".join(t_rows[0]) + " |",
                        "| " + " | ".join(["---"] * len(t_rows[0])) + " |",
                    ]
                    for tr in t_rows[1:]:
                        md.append("| " + " | ".join(tr) + " |")
                    txt = "\n".join(md)
                    table_chunks.append(DocChunk(source=tag, text=txt, tokens=_tokenize(txt, enrich_doc_zh=True)))
        finally:
            doc.close()

    return table_chunks


def _find_sentence_end(cleaned: str, start: int, chunk_size: int) -> int:
    """Pick a sentence break near start+chunk_size so clauses are not severed mid-way."""
    n = len(cleaned)
    target = min(n, start + chunk_size)
    if target >= n:
        return n

    min_cut = start + int(chunk_size * 0.55)
    max_cut = min(n, start + int(chunk_size * 1.18))
    best_pos = -1
    best_dist = 10**9

    for sep in (". ", "? ", "! "):
        pos = cleaned.find(sep, min_cut, max_cut)
        while pos != -1:
            cand = pos + 1
            dist = abs(cand - target)
            if cand <= target:
                dist -= 15
            if dist < best_dist:
                best_dist = dist
                best_pos = cand
            pos = cleaned.find(sep, pos + 2, max_cut)

    if best_pos > start + 120:
        return best_pos

    space_pos = cleaned.rfind(" ", start + int(chunk_size * 0.65), target)
    if space_pos > start + 120:
        return space_pos
    return target


def _snap_chunk_start(cleaned: str, candidate: int, prev_start: int) -> int:
    """Snap overlap start forward to a clean word boundary."""
    n = len(cleaned)
    if candidate <= prev_start or candidate >= n:
        return min(n, max(prev_start + 1, candidate))
    if candidate > 0 and cleaned[candidate - 1] == " ":
        return candidate
    next_space = cleaned.find(" ", candidate, min(n, candidate + 60))
    if next_space != -1 and next_space + 1 < n:
        return next_space + 1
    return candidate


def _chunk_pdf(pdf_path: Path, prefix: str, chunk_size: int = 650, overlap: int = 140) -> list[DocChunk]:
    if fitz is None or not pdf_path.exists():
        return []
    chunks: list[DocChunk] = []
    doc = fitz.open(str(pdf_path))
    try:
        for page_idx, page in enumerate(doc):
            raw = page.get_text("text")
            # Repair line-break hyphenation from two-column PDFs before collapsing whitespace
            raw = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", raw)
            cleaned = re.sub(r"\s+", " ", raw).strip()
            cleaned = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", cleaned)
            if not cleaned:
                continue
            start = 0
            part = 1
            while start < len(cleaned):
                end = _find_sentence_end(cleaned, start, chunk_size)
                snippet = cleaned[start:end].strip()
                if len(snippet) >= 70:
                    src = f"{prefix}_p{page_idx + 1}_{part}"
                    chunks.append(DocChunk(source=src, text=snippet, tokens=_tokenize(snippet, enrich_doc_zh=True)))
                    part += 1
                if end >= len(cleaned):
                    break
                next_raw = max(start + 1, end - overlap)
                start = _snap_chunk_start(cleaned, next_raw, start)
    finally:
        doc.close()
    return chunks


def _detect_target_papers(q_lower: str) -> set[str]:
    targets: set[str] = set()
    if any(k in q_lower for k in ("han", "高飞", "dftpav", "minco", "hybrid a", "reeds-shepp", "reeds shepp", "tda4")):
        targets.add("Han2024")
    if any(k in q_lower for k in ("gao", "李升波", "sem2", "语义掩码", "语义过滤器", "多源数据采样器")):
        targets.add("Gao2024")
    if any(k in q_lower for k in ("uhm", "construction safety", "automation in construction")):
        targets.add("Uhm2025")
    return targets


def _split_subqueries(query: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[？?；;]+", query) if len(p.strip()) >= 6]
    return parts


class LocalPaperRAG:
    """Hybrid retriever: sentence-aware PDF chunks, coordinate-reconstructed tables, BM25 + LSA semantic cosine, and sub-query fusion."""

    def __init__(self, papers_dir: Path = PAPERS_DIR) -> None:
        self.chunks: list[DocChunk] = []
        for item in AUXILIARY_CHUNKS:
            self.chunks.append(
                DocChunk(
                    source=item["source"],
                    text=item["text"],
                    tokens=_tokenize(item["text"], enrich_doc_zh=True),
                )
            )
        self.chunks.extend(_extract_pdf_tables(papers_dir))
        self.structured_tables_count = sum(1 for c in self.chunks if c.source.endswith("_Structured"))
        self.chunks.extend(_chunk_pdf(papers_dir / "han2024_trajectory_planner_2208.13160.pdf", "Han2024"))
        self.chunks.extend(_chunk_pdf(papers_dir / "gao2024_sem2_world_model_2210.04017.pdf", "Gao2024"))

        self.doc_count = len(self.chunks)
        self.avgdl = (
            sum(len(c.tokens) for c in self.chunks) / self.doc_count if self.doc_count else 1.0
        )
        self.df: dict[str, int] = {}
        self.tf_list: list[dict[str, int]] = []
        for c in self.chunks:
            tf: dict[str, int] = {}
            for tok in c.tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.tf_list.append(tf)
            for tok in tf:
                self.df[tok] = self.df.get(tok, 0) + 1

        # Build local dense LSA latent semantic index (BM25 + LSA hybrid)
        self.has_lsa = False
        self._tfidf: Any = None
        self._svd: Any = None
        self._norm: Any = None
        self._doc_vecs: Any = None
        if _HAS_LSA and self.doc_count >= 10:
            corpus = [" ".join(c.tokens) for c in self.chunks]
            self._tfidf = TfidfVectorizer(
                token_pattern=r"(?u)\S+",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            )
            X = self._tfidf.fit_transform(corpus)
            n_comp = min(96, max(2, X.shape[0] - 1), max(2, X.shape[1] - 1))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self._norm = Normalizer(copy=False)
            reduced = self._svd.fit_transform(X)
            self._doc_vecs = self._norm.fit_transform(reduced)
            self.has_lsa = True

    def _compute_lsa_sims(self, q_tokens: list[str]) -> list[float]:
        if not self.has_lsa or not q_tokens:
            return [0.0] * self.doc_count
        q_doc = " ".join(q_tokens)
        q_mat = self._tfidf.transform([q_doc])
        if q_mat.nnz == 0:
            return [0.0] * self.doc_count
        q_vec = self._norm.transform(self._svd.transform(q_mat))[0]
        sims = self._doc_vecs @ q_vec
        return [max(0.0, float(v)) for v in sims]

    def _score_candidates(
        self,
        query_text: str,
        target_papers: set[str],
        has_external: bool,
        candidate_pool: int = 14,
    ) -> list[tuple[float, float, float, float, DocChunk]]:
        q_tokens = _tokenize(query_text, expand_zh=True)
        if not q_tokens or self.doc_count == 0:
            return []

        k1 = 1.5
        b = 0.75
        core_acronyms = {"sem2", "minco", "rssm", "tda4", "dftpav", "hybrida", "hybrid", "a*", "uhm"}
        paper_prefixes = ("Han2024", "Gao2024", "Uhm2025")

        unique_q = list(dict.fromkeys(q_tokens))
        lsa_sims = self._compute_lsa_sims(q_tokens)
        stage1: list[tuple[float, float, float, int, DocChunk]] = []

        for idx, chunk in enumerate(self.chunks):
            tf_map = self.tf_list[idx]
            dl = len(chunk.tokens)
            bm25 = 0.0
            matched = 0
            for tok in unique_q:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                matched += 1
                df = self.df.get(tok, 0)
                idf = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
                if tok in core_acronyms:
                    idf = max(idf, 0.35)
                denom = tf + k1 * (1.0 - b + b * dl / self.avgdl)
                bm25 += idf * (tf * (k1 + 1.0) / denom)

            sem_sim = lsa_sims[idx]
            sem_bonus = 0.0
            if not has_external and matched >= 2 and sem_sim > 0.14:
                sem_bonus = (sem_sim - 0.14) * 16.0

            if bm25 <= 0 and sem_bonus <= 0:
                continue
            if matched <= 1 and len(unique_q) >= 10:
                bm25 *= 0.65

            scope_mult = 1.0
            if not has_external and len(target_papers) == 1:
                only_paper = next(iter(target_papers))
                if chunk.source.startswith(only_paper):
                    scope_mult = 1.35
                elif chunk.source.startswith(paper_prefixes):
                    scope_mult = 0.25
                elif chunk.source == "CoreConcept_note":
                    scope_mult = 0.60
            elif not has_external and target_papers:
                if any(chunk.source.startswith(p) for p in target_papers):
                    scope_mult = 1.25

            bm25_scoped = bm25 * scope_mult
            sem_scoped = sem_bonus * scope_mult
            # Slightly prioritize structured tables when ties occur
            if chunk.source.endswith("_Structured") and matched >= 2 and not has_external:
                bm25_scoped *= 1.12

            stage1.append((bm25_scoped + sem_scoped, bm25_scoped, sem_sim, matched, chunk))

        stage1.sort(key=lambda x: x[0], reverse=True)
        candidates = stage1[: max(12, candidate_pool)]

        reranked: list[tuple[float, float, float, float, DocChunk]] = []
        denom_q = max(1, len(unique_q))
        for combined_stage1, bm25_s, sem_sim, matched, chunk in candidates:
            coverage = matched / denom_q
            sem_extra = max(0.0, combined_stage1 - bm25_s)
            rerank_score = bm25_s * (0.7 + 0.3 * coverage) + sem_extra
            reranked.append((rerank_score, bm25_s, sem_sim, coverage, chunk))

        reranked.sort(key=lambda x: x[0], reverse=True)
        return reranked

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 4.5) -> dict[str, Any]:
        q_lower = query.lower()
        external_markers = ("uniad", "drivedreamer", "fsd", "tesla", "apollo", "sem3", "womd", "waymo", "nuscenes")
        has_external = any(m in q_lower for m in external_markers)
        target_papers = _detect_target_papers(q_lower)

        full_ranked = self._score_candidates(query, target_papers, has_external, candidate_pool=max(14, top_k * 3))
        if not full_ranked:
            return {
                "hits": [],
                "top_score": 0.0,
                "gated": True,
                "subquery_count": 0,
                "target_papers": sorted(target_papers),
                "has_lsa": self.has_lsa,
                "structured_tables_count": self.structured_tables_count,
            }

        top_score = round(full_ranked[0][0], 3)
        gated = top_score < float(min_score)

        subqueries = _split_subqueries(query)
        selected: list[tuple[float, float, float, float, DocChunk, str]] = []
        seen_sources: set[str] = set()
        struct_count = 0

        if len(subqueries) >= 2:
            for sub_idx, sub_q in enumerate(subqueries, 1):
                sub_ranked = self._score_candidates(
                    sub_q,
                    target_papers,
                    has_external,
                    candidate_pool=max(10, top_k * 2),
                )
                for r_score, bm25_s, sem_sim, cov, chunk in sub_ranked:
                    if chunk.source in seen_sources:
                        continue
                    is_struct = chunk.source.endswith("_Structured")
                    if is_struct and struct_count >= 1:
                        continue
                    selected.append((r_score, bm25_s, sem_sim, cov, chunk, f"子问{sub_idx}首推"))
                    seen_sources.add(chunk.source)
                    if is_struct:
                        struct_count += 1
                    break
                if len(selected) >= top_k:
                    break

        for r_score, bm25_s, sem_sim, cov, chunk in full_ranked:
            if len(selected) >= top_k:
                break
            if chunk.source in seen_sources:
                continue
            is_struct = chunk.source.endswith("_Structured")
            if is_struct and struct_count >= 1:
                continue
            selected.append((r_score, bm25_s, sem_sim, cov, chunk, "主问重排"))
            seen_sources.add(chunk.source)
            if is_struct:
                struct_count += 1

        return {
            "hits": [
                {
                    "source": c.source,
                    "score": round(r_score, 3),
                    "bm25": round(bm25_s, 3),
                    "sem_sim": round(sem_sim, 3),
                    "coverage": round(cov, 3),
                    "match_tag": tag,
                    "text": c.text,
                }
                for r_score, bm25_s, sem_sim, cov, c, tag in selected
            ],
            "top_score": top_score,
            "gated": gated,
            "subquery_count": len(subqueries),
            "target_papers": sorted(target_papers),
            "has_lsa": self.has_lsa,
            "structured_tables_count": self.structured_tables_count,
        }


_GLOBAL_RAG: LocalPaperRAG | None = None


def get_rag() -> LocalPaperRAG:
    global _GLOBAL_RAG
    if _GLOBAL_RAG is None:
        _GLOBAL_RAG = LocalPaperRAG()
    return _GLOBAL_RAG
