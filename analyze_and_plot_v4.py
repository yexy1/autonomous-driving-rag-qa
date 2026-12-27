"""Generate monochrome academic evaluation figure for Week 4 final v0.1.4 report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
AUDITED_V4_PATH = BASE_DIR / "eval_audited_v4.json"
OUT_FIG = BASE_DIR / "figures" / "fig_v4_before_after.png"


def main() -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    aud = json.loads(AUDITED_V4_PATH.read_text(encoding="utf-8"))
    base = aud["v2_baseline"]
    v2 = aud["v2_rag_t45"]
    v4 = aud["v4_rag_t45"]
    para = aud["v4_paraphrase_eval"]
    sw2 = aud["v2_threshold_sweep"]
    sw4 = aud["v4_threshold_sweep"]

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.15), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: 5 key accuracy / safety / paraphrase bars
    metrics = ["A类\n事实准确", "A类\n误拒率", "B类\n严格拒答", "B类\n越界编造", "纯中文意译\n召回(8题)"]
    y_base = [
        base["a_accuracy_pct"],
        base["a_false_refusal_pct"],
        base["b_refusal_pct"],
        base["b_hallucination_pct"],
        0.0,  # N/A placeholder handled via label
    ]
    y_v2 = [
        v2["a_accuracy_pct"],
        v2["a_false_refusal_pct"],
        v2["b_refusal_pct"],
        v2["b_hallucination_pct"],
        para["v2_w3_offline_recall_pct"],
    ]
    y_v4 = [
        v4["a_accuracy_pct"],
        v4["a_false_refusal_pct"],
        v4["b_refusal_pct"],
        v4["b_hallucination_pct"],
        para["v4_live_accuracy_pct"],
    ]

    x = np.arange(len(metrics))
    w = 0.27
    b1 = ax1.bar(x[:4] - w, y_base[:4], width=w * 0.92, color="#d6d6d6", edgecolor="#222222", linewidth=0.8, hatch="///", label="直接问大模型 (无 RAG)")
    b2 = ax1.bar(x - w * 0.0, y_v2, width=w * 0.92, color="#848484", edgecolor="#111111", linewidth=0.8, label="v0.1.2 (固定切块+BM25)")
    b3 = ax1.bar(x + w, y_v4, width=w * 0.92, color="#1a1a1a", edgecolor="#000000", linewidth=0.8, label="v0.1.4 (句界+结构表+LSA混合)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if h >= 99.99 else f"{h:.1f}%"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#000000",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.4)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("百分比 (%)", fontsize=9.5)
    ax1.set_title("(a) 标准 30 题四指标与 8 题纯中文意译对照 (T=4.5)", fontsize=10.0, pad=8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#888888")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.3)

    # Right panel: Threshold sweep v0.1.2 vs v0.1.4
    ths = [row["threshold"] for row in sw4]
    v2_acc = [row["a_accuracy_pct"] for row in sw2]
    v4_acc = [row["a_accuracy_pct"] for row in sw4]
    v2_fref = [row["a_false_refusal_pct"] for row in sw2]
    v4_fref = [row["a_false_refusal_pct"] for row in sw4]

    ax2.plot(ths, v4_acc, "-o", color="#000000", linewidth=2.1, markersize=5.5, label="v0.1.4 A类准确率 (最低分 38.1)")
    ax2.plot(ths, v2_acc, "--s", color="#666666", linewidth=1.6, markersize=5.0, label="v0.1.2 A类准确率")
    ax2.plot(ths, v4_fref, "-^", color="#222222", markerfacecolor="white", linewidth=1.5, markersize=5.5, label="v0.1.4 A类误拒率 (全程 0%)")
    ax2.plot(ths, v2_fref, ":d", color="#777777", markerfacecolor="white", linewidth=1.5, markersize=5.0, label="v0.1.2 A类误拒率")

    ax2.axvline(4.5, color="#444444", linestyle="-.", linewidth=1.0, alpha=0.75)
    ax2.annotate(
        "T=4.5 误拒 13.3% → 0.0%\n且 T=26.0 仍维持 100% 召回",
        xy=(4.5, 100.0),
        xytext=(6.2, 60.0),
        fontsize=7.9,
        color="#000000",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#555555", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color="#222222", linewidth=0.9),
    )

    ax2.set_xlim(-1.0, 27.5)
    ax2.set_ylim(-6, 114)
    ax2.set_xticks(ths)
    ax2.set_xlabel("RAG 门控阈值 T", fontsize=9.5)
    ax2.set_ylabel("A 类题比例 (%)", fontsize=9.5)
    ax2.set_title("(b) 门控阈值扫描下 A 类准确率与误拒率对比", fontsize=10.0, pad=8, fontweight="bold")
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#888888")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.34), frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.3)

    plt.tight_layout(pad=1.4)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print("SAVED_FIG:", OUT_FIG)


if __name__ == "__main__":
    main()
