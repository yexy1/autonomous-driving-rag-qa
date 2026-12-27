"""Generate two publication-grade monochrome figures for the 16-page Week 5 final report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RES_V2 = BASE_DIR / "eval_results_v2.json"
RES_V4 = BASE_DIR / "eval_results_v4.json"
RES_V5 = BASE_DIR / "eval_false_accept_v5.json"

OUT_LOOP = BASE_DIR / "figures" / "fig_v5_closed_loop.png"
OUT_AUDIT = BASE_DIR / "figures" / "fig_v5_false_accept_audit.png"


def plot_closed_loop() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11.4, 5.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, header_bg="#222222", body_bg="#f8f8f8"):
        # Main card
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=body_bg, edgecolor="#111111", linewidth=1.2, zorder=2
        )
        ax.add_patch(rect)
        # Header band
        hh = 9.5
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor=header_bg, edgecolor="#111111", linewidth=1.0, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=9.6, color="white", fontweight="bold", zorder=4)
        # Body text
        top_y = y + h - hh - 4.2
        step = (h - hh - 6.0) / max(1, len(lines))
        for i, ln in enumerate(lines):
            ax.text(x + 2.0, top_y - i * step, ln, ha="left", va="top",
                    fontsize=8.3, color="#111111", zorder=4)

    # Top row: Stage 1 (left) -> Stage 2 (right)
    draw_box(
        3.0, 56.0, 42.0, 39.0,
        "阶段一：问题暴露 (v0.1.2, T=4.5)",
        [
            "- 30 题四指标测出真实边界：A 类准确 86.7% (13/15)",
            "- 默认阈值存在 13.3% (2/15) 局部误拒：A13 与 A09",
            "- 阈值扫描下 A03 (13.51)、A06 (21.71) 最先误失",
            "- 无提示纯中文意译 8 题离线召回仅 37.5% (3/8)",
        ],
        header_bg="#4a4a4a", body_bg="#fafafa"
    )

    draw_box(
        55.0, 56.0, 42.0, 39.0,
        "阶段二：切片级溯源定位（日志逐行核对）",
        [
            "- A13 漏掉 Gao2024_p9_3 (第4位)：650字硬切腰斩",
            "  \"The SAC is not tested\" 且 Han2024_p12_1 抢走第2席",
            "- A09 漏掉 Gao2024_p10_6 (第5位)：天气图注 p10_1/2",
            "  与 Table III 占满 Top-3，且 p10_6 含断词 \"de- notes\"",
        ],
        header_bg="#333333", body_bg="#f6f6f6"
    )

    # Bottom row: Stage 4 (left) <- Stage 3 (right) forming closed-loop cycle
    draw_box(
        55.0, 5.0, 42.0, 39.0,
        "阶段三：五项定向检索与工程改造 (v0.1.5)",
        [
            "1) 修复跨行断词 + 句界切分 (0.55–1.18L, 重叠140)",
            "2) 单论文限定 (1.35x/0.25x) + 子问均衡 (Top-4, 限1表)",
            "3) PyMuPDF 坐标重建 6 张结构表 (全库 270 切片, M.JK)",
            "4) BM25+LSA (96维) + 单字屏蔽 (>=2词, B09 压回 2.73)",
            "5) 多轮指代继承检索 + 会话导出 + 一键 4 项自动校验",
        ],
        header_bg="#1f1f1f", body_bg="#f2f2f2"
    )

    draw_box(
        3.0, 5.0, 42.0, 39.0,
        "阶段四：0.0% 误拒闭环与防误纳验证",
        [
            "- A13 / A09 完整召回：A 类准确率 86.7% -> 100.0%",
            "- A 类误拒率 13.3% -> 0.0%；纯中文意译 37.5% -> 100.0%",
            "- 读表耗时降低：平均耗时 2602 ms -> 2112 ms (-18.8%)",
            "- 防新误纳闭环：B01–B15 (15/15) + 对抗 B16–B20 (5/5)",
            "  全部严格拒答，端到端越界误纳率保持 0.0% (20/20)",
        ],
        header_bg="#000000", body_bg="#efefef"
    )

    # Arrows forming clockwise loop: 1 -> 2 -> 3 -> 4 -> (dashed verify back to 1)
    arrow_kw = dict(arrowstyle="-|>,head_width=0.6,head_length=0.9", lw=1.8, color="#111111")
    ax.annotate("", xy=(54.2, 75.0), xytext=(45.8, 75.0), arrowprops=arrow_kw)
    ax.text(50.0, 78.2, "日志归因", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax.annotate("", xy=(76.0, 44.8), xytext=(76.0, 55.2), arrowprops=arrow_kw)
    ax.text(78.0, 50.0, "精准修复", ha="left", va="center", fontsize=8.4, fontweight="bold")

    ax.annotate("", xy=(45.8, 25.0), xytext=(54.2, 25.0), arrowprops=arrow_kw)
    ax.text(50.0, 28.2, "实测复核", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax.annotate("", xy=(24.0, 55.2), xytext=(24.0, 44.8),
                arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", lw=1.3, ls="--", color="#555555"))
    ax.text(25.6, 50.0, "回归清零\n与边界守卫", ha="left", va="center", fontsize=8.0, color="#333333")

    ax.set_title("“误拒 13.3% -> 切片级定位 -> 定向改造 -> 0.0% 闭环验证”全链路示意图",
                 fontsize=10.8, fontweight="bold", pad=4)
    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_LOOP, dpi=300)
    plt.close(fig)
    print("SAVED_LOOP:", OUT_LOOP)


def plot_false_accept_audit() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    r2 = {x["id"]: x for x in json.loads(RES_V2.read_text(encoding="utf-8"))["items"]}
    r4 = {x["id"]: x for x in json.loads(RES_V4.read_text(encoding="utf-8"))["items"]}
    r5 = json.loads(RES_V5.read_text(encoding="utf-8"))["items"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.45), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: B01-B15 Top-1 scores before vs after + B18 adversarial gate check
    b_ids = [f"B{i:02d}" for i in range(1, 16)]
    s_v2 = [r2[bid]["rag"]["top_score"] for bid in b_ids]
    s_v4 = [r4[bid]["rag"]["top_score"] for bid in b_ids]

    y = np.arange(len(b_ids))[::-1]
    h = 0.36
    ax1.barh(y + h / 2, s_v2, height=h, color="#bdbdbd", edgecolor="#222222", linewidth=0.7, label="v0.1.2 最高检索分")
    ax1.barh(y - h / 2, s_v4, height=h, color="#262626", edgecolor="#000000", linewidth=0.7, label="v0.1.5 混合检索分 (全员拒答)")

    ax1.axvline(4.5, color="#000000", linestyle="-.", linewidth=1.1, label="门控阈值 T=4.5")
    # Highlight B09 regression guard in clear open space on upper-right!
    b09_y = y[b_ids.index("B09")]
    ax1.annotate(
        "B09 防护成效：\n未屏蔽 LSA 曾达 14.10\n单字屏蔽后压回 2.73 (<4.5)",
        xy=(2.73, b09_y - h / 2),
        xytext=(24.0, b09_y + 1.15),
        fontsize=7.3,
        color="#000000",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#333333", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color="#111111", linewidth=0.9),
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(b_ids, fontsize=8.0)
    ax1.set_xlim(0, 65)
    ax1.set_xlabel("Top-1 检索分（含同论文关键词的陷阱在生成层复核拒答）", fontsize=8.4)
    ax1.set_title("(a) 库外陷阱 B01–B15 检索得分与 B09 防误纳对比", fontsize=9.6, fontweight="bold", pad=6)
    ax1.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45, color="#888888")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.2)

    # Right panel: End-to-end safety audit summary across 4 categories
    cats = ["B类标准陷阱\n严拒率 (15题)", "B类对抗陷阱\n严拒率 (5题)", "全部库外题\n越界误纳率 (20题)", "A类+P类有效题\n全对召回率 (23题)"]
    # Baseline has no B16-B20 or P01-P08 so compare v0.1.2 vs v0.1.5 + show baseline where measured
    v_base = [53.3, 0.0, 46.7, 13.3]  # For B16-20/P01-08 baseline is N/A -> mark cleanly
    v_2 = [100.0, np.nan, 0.0, 69.6]   # (13+3)/23 = 69.6%
    v_5 = [100.0, 100.0, 0.0, 100.0]

    x = np.arange(len(cats))
    bw = 0.28
    # Plot v0.1.2 (skip bar 1 where N/A) and v0.1.5 cleanly
    b_old = ax2.bar(x[[0, 2, 3]] - bw / 2, [100.0, 0.0, 69.6], width=bw, color="#9e9e9e", edgecolor="#111111", linewidth=0.8, label="v0.1.2（改前）")
    b_new = ax2.bar(x + bw / 2, v_5, width=bw, color="#1a1a1a", edgecolor="#000000", linewidth=0.8, label="v0.1.5（改后含对抗实测）")

    for bar in b_old:
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
    for bar in b_new:
        val = bar.get_height()
        lbl = "100%" if val >= 99.9 else "0.0%"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.text(x[1] - bw / 2, 5.0, "未测", ha="center", va="bottom", fontsize=7.2, color="#666666")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("百分比 (%)", fontsize=9.0)
    ax2.set_title("(b) 改前改后防误纳与有效召回双层安全审计汇总", fontsize=9.6, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#888888")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT_AUDIT, dpi=300)
    plt.close(fig)
    print("SAVED_AUDIT:", OUT_AUDIT, "| v5 adversarial count:", len(r5))


if __name__ == "__main__":
    plot_closed_loop()
    plot_false_accept_audit()
