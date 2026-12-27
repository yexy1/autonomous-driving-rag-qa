# 路途与推演 · 自动驾驶路径规划与世界模型智能问答系统 (`v0.1.5-final`)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#1-环境准备)
[![RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20LSA%20%2B%20%E5%9D%90%E6%A0%87%E5%BB%BA%E8%A1%A8-black.svg)](#核心检索与防误纳机制)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

一套**零重型数据库依赖、纯 Python 标准库 + 轻量前端即可单机复现**的学术文献检索增强生成（RAG）智能问答系统，聚焦 **自动驾驶路径规划与轨迹优化** 及 **自动驾驶世界模型** 两大方向。

本项目完整记录并实现了从“基础云端 API 接入”到“发现 **13.3% 局部误拒** → **切片级日志溯源** → **五项工程改造** → **0.0% 误拒与 0.0% 新增误纳双层安全闭环**”的全过程，附带开源论文 PDF、38 题 + 5 题对抗评测集、一键校验套件与全部实验图表，**照着本文步骤 3 分钟即可在本地完整跑通并复现**。

---

## 目录

- [运行效果预览](#运行效果预览)
- [核心指标一览](#核心指标一览)
- [从零开始复现指南（5 步上手）](#从零开始复现指南5-步上手)
  - [1. 环境准备与下载代码](#1-环境准备与下载代码)
  - [2. 安装依赖](#2-安装依赖)
  - [3. 运行离线一键自检（无需 API Key）](#3-运行离线一键自检无需-api-key)
  - [4. 配置云端大模型 API Key](#4-配置云端大模型-api-key)
  - [5. 启动网页端 / 命令行问答](#5-启动网页端--命令行问答)
- [三种问答模式说明](#三种问答模式说明)
- [核心检索与防误纳机制](#核心检索与防误纳机制)
- [复现全部实验与图表](#复现全部实验与图表)
- [项目目录结构](#项目目录结构)
- [内置核心论文知识底座](#内置核心论文知识底座)
- [常见问题排查（FAQ）](#常见问题排查faq)

---

## 运行效果预览

### 1. 纯中文意译问答命中结构化表格 + 原文溯源 + 一键导出

无须输入任何英文缩写或“Table II”提示，直接用中文提问即可同时命中因果长句与 PyMuPDF 坐标重建的结构化表格，并支持一键导出 Markdown / JSON 会话证据链：

![v0.1.5 网页端实测：纯中文意译 P03 命中结构化表 II 与会话导出](figures/fig_ui_p03_demo.png)

### 2. 严格门控 RAG 模式 vs 日常库外自动回退模式对照

- **上图 (a) 严格门控模式**：复核复合双问 A09，子问均衡召回同时拉入 `TableIII_Structured` 与 `p10_6`，双问全对且标注原文片段号；
- **下图 (b) 三模式面板与库外回退模式**：面对知识库外的 UniAD 问题，自动提示“内部知识库未命中”并分流至云端大模型补充作答。

![严格门控复核 A09 全对与日常回退模式 UniAD 自动分流对照](figures/fig_ui_modes_compare.png)

---

## 核心指标一览

基于 30 题双类标准集（`eval_dataset_v2.json`：15 道库内深入题 `A01–A15` + 15 道高仿库外陷阱 `B01–B15`）、8 题无英文提示纯中文意译集（`eval_paraphrase_v4.json`：`P01–P08`）以及 5 道针对性对抗混合陷阱（`B16–B20`）的实测结果（DeepSeek 官方接口 `deepseek-flash`，`T=4.5`）：

| 评测方案 / 版本 | A 类事实准确率 (15题) | A 类误拒率 (15题) | B 类严格拒答率 (15题) | B 类越界编造/失效率 | 8 题纯中文意译 | 5 题对抗陷阱误纳 | 单题平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 直接问大模型（Baseline） | 13.3% (2/15) | 13.3% (2/15) | 53.3% (8/15) | 46.7% (7/15) | — | — | 7014 ms |
| `v0.1.2` 固定 650 字切块 + BM25 | 86.7% (13/15) | 13.3% (2/15) | 100.0% (15/15) | 0.0% (0/15) | 37.5% (3/8 召回) | — | 2602 ms |
| **`v0.1.5` 混合检索 + 6 张坐标结构表** | **100.0% (15/15)** | **0.0% (0/15)** | **100.0% (15/15)** | **0.0% (0/15)** | **100.0% (8/8 全对)** | **0.0% (0/5)** | **2112 ms** |

---

## 从零开始复现指南（5 步上手）

### 1. 环境准备与下载代码

确保本机已安装 **Python 3.10 及以上版本**（Windows / macOS / Linux 均可），在终端中克隆本仓库并进入目录：

```bash
git clone https://github.com/yexy1/autonomous-driving-rag-qa.git
cd autonomous-driving-rag-qa
```

> 仓库内 `papers/` 目录已自带两篇开源 arXiv 论文 PDF 全文，无需额外找论文即可直接构建 270 条知识切片与 6 张坐标结构表。

### 2. 安装依赖

建议使用虚拟环境，安装 4 个轻量依赖包即可（无需安装 PyTorch、LangChain 或独立向量数据库）：

```bash
# （可选）创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 运行离线一键自检（无需 API Key）

在填 API Key 之前，先跑一遍离线自检，确认本地 PDF 切块、6 张结构化表格重建、BM25+LSA 混合检索、多轮指代继承以及本地 HTTP `/api/health` 接口全部正常：

```bash
python verify_all.py
```

（Windows 用户也可以直接双击根目录下的 `一键校验评测.bat`。）

正常情况下你会看到如下输出：

```text
=== [1/4] 知识库切片、结构化表格与 LSA 混合检索校验 ===
总切片数: 270 | 结构化重建表格数: 6 | LSA 语义索引启用: True
30题离线召回通过率: A类 15/15 | B类门控直拦 2/15 (['B09', 'B12'])

=== [2/4] 无提示词纯中文意译 8 题鲁棒性离线召回校验 ===
  [PASS] P01 ... ~ [PASS] P08 ...

=== [3/4] 多轮指代继承检索校验 ===
  [Han指代继承] ... -> ok=True
  [Gao指代继承] ... -> ok=True

=== [4/4] 本地 HTTP 服务与 /api/health 元信息校验 ===
  /api/health: {'status': 'ok', 'version': '0.1.5-final', ..., 'chunks': 270, 'structured_tables': 6, 'has_lsa': True}

离线一键校验结论: ALL PASSED
```

### 4. 配置云端大模型 API Key

本系统默认对接 **DeepSeek 官方 OpenAI 兼容接口**（`https://api.deepseek.com/v1`，默认模型 `deepseek-flash`），同时也支持替换为任意 OpenAI 兼容 API（如 `deepseek-chat`、通义千问、硅基流动、本地 Ollama/vLLM 等）。

你可以任选下面 **两种方式之一** 配置密钥（切勿把真实密钥写死进代码或提交到 GitHub）：

- **方式 A（最简单，推荐新手）**：直接跳过环境变量，在第 5 步打开网页后，把 API Key 粘贴到页面顶部的 `API Key` 密码框即可（仅保存在当前会话请求中，不落盘）。
- **方式 B（终端临时环境变量，适合同时跑 CLI 与评测脚本）**：

  **Windows PowerShell：**
  ```powershell
  $env:LLM_API_KEY="你的API密钥"
  # 如需更换其他 OpenAI 兼容服务或模型（可选）：
  # $env:LLM_API_BASE="https://api.deepseek.com/v1"
  # $env:LLM_MODEL="deepseek-flash"
  ```

  **macOS / Linux (Bash/Zsh)：**
  ```bash
  export LLM_API_KEY="你的API密钥"
  ```

### 5. 启动网页端 / 命令行问答

#### 启动网页端（推荐）

```bash
python app.py --open
```

- Windows 用户也可直接双击 `启动问答原型_v0.1.bat`。
- 启动后会自动打开浏览器访问 `http://127.0.0.1:8000`（使用期间请保持终端窗口开启，按 `Ctrl+C` 停止）。
- 页面顶部状态栏显示 `服务就绪 (0.1.5-final) · 270 切片 / 6 结构表 / BM25+LSA` 即表示全部模块加载成功。

> ⚠️ **注意**：请务必通过 `http://127.0.0.1:8000` 访问，**不要直接双击 `index.html`**（`file://` 协议下浏览器的同源策略会拦截 `/api/chat/stream` 请求导致 `Failed to fetch`）。

#### 启动命令行流式交互（CLI）

```bash
python app.py --cli
```

支持交互指令：`/mode planning|world_model|general`、`/rag on|off`、`/fallback on|off`、`/export`（导出 Markdown 与 JSON）、`/clear`、`/exit`。

---

## 三种问答模式说明

网页端右上角及设置面板提供三档策略一键切换：

1. **直接问大模型（无 RAG）**：不检索本地论文，用于对照测试模型原生记忆与幻觉表现。
2. **加门控 RAG 问大模型（库外拒答）**：关闭云端回退；低于检索门控阈值 `T=4.5` 时 **1 ms 内直接拒答（0 Token 消耗）**，高于阈值时严格要求仅依据检索原文作答并标注 `[切片ID]`，库外问题一律诚实拒答。
3. **RAG 优先 + 库外自动问大模型（日常默认）**：优先用本地论文知识库作答并给出原文依据；若问题超出库内范围（如询问 UniAD、DriveDreamer 等外部论文），自动标注“内部知识库未命中”并调用云端大模型直接补充回答。

---

## 核心检索与防误纳机制

### “误拒 13.3% → 切片级定位 → 五项改造 → 0.0% 闭环验证”全链路

![误拒 13.3% 到 0.0% 闭环验证全链路设计图](figures/fig_v5_closed_loop.png)

1. **跨行断词修复与句界感知切分**（`rag_store.py`）：修复双栏 PDF 换行连字符断词（如 `de- notes` → `denotes`），将切块窗口设为 `0.55–1.18 × 650` 字符并在句末标点截断（重叠 `140` 字符），避免像 `A13` 那样把 `"The SAC is not tested ..."` 整句腰斩。
2. **显式论文归属约束与复合子问均衡召回**：问题明确指向单篇库内论文时，目标论文 `1.35×` 加权、无关论文 `0.25×` 降权（清除 `A13` 中跨论文表头 `Han2024_p12_1` 抢占第 2 席的干扰）；按问号/分号拆分子问逐一保底首推，并约束单轮最多纳入 1 张结构化表格（`struct_count < 1`），防止表格挤掉原理解释句。
3. **PyMuPDF 坐标级双栏表格重建**：读取 PDF 行边框坐标 `(x0, y0, x1)` 自动滤除左侧图注并还原 6 张行列对齐 Markdown 表格（含 `M.A/M.JK/M.TE` 均值口径表头说明），既消灭错行读数，又将推理模型读表耗时从 `2602 ms` 降至 `2112 ms`。
4. **BM25 + 96 维 LSA 混合检索 + 单字符碰撞防护**：结合中英同义词桥接与 `TfidfVectorizer + TruncatedSVD(96)` 潜语义余弦，使 8 道无提示纯中文意译题召回率从 `37.5%` 跃升至 `100.0%`；同时规定 **仅当命中词项 `matched >= 2` 才启用 LSA 加分且单字符命中对 BM25 乘以 `0.65` 衰减**，彻底修复早期 `B09` 中单位字母 `h` 误撞公式矩阵 `H` 导致的得分虚高回归（`14.10 → 2.73`）。
5. **多轮追问指代继承检索**（`llm_client.py`）：追问出现“它 / 该论文 / 这篇论文”等代词时，自动回溯上一轮锚定的论文标识拼接检索。

#### 关键诊断与对比图

| 误拒案例 A13/A09 切片排位前后对比 | 跨版本 30 题四指标 + 8 题意译 + 阈值扫描 |
| :---: | :---: |
| ![A13与A09误拒案例切片排位对比](figures/fig_v4_chunk_diagnosis.png) | ![跨版本四指标与阈值扫描对比](figures/fig_v4_before_after.png) |

| 38 题最高检索分分布分离（有效题全 >= 27.4） | 防“新误纳”双层安全审计（含 B09 回归抑制与 B16–B20 对抗实测） |
| :---: | :---: |
| ![38题最高检索分分布分离](figures/fig_v4_score_separation.png) | ![防误纳双层安全审计与B09回归压制](figures/fig_v5_false_accept_audit.png) |

---

## 复现全部实验与图表

配置好 `LLM_API_KEY` 环境变量后，可按需运行以下命令复现全部评测数据与图表：

```bash
# 1. 离线 4 项基础校验 + 联网三模式 5 题快速抽测
python verify_all.py --live

# 2. 完整 38 题评测（30 题标准集 + 8 题纯中文意译），生成 eval_results_v4.json
python eval_benchmark_v4.py

# 3. 5 题高强度对抗混合陷阱（B16–B20）防新误纳实测，生成 eval_false_accept_v5.json
python eval_false_accept_v5.py

# 4. 离线重绘论文级对比图表（无需 API Key，基于仓库自带 JSON 日志即可运行）
python analyze_and_plot_v4.py
python plot_final_report_figs.py
```

---

## 项目目录结构

```text
autonomous-driving-rag-qa/
├── app.py                        # 轻量 HTTP + SSE 流式服务与 CLI 入口
├── index.html                    # 单页零构建前端（三模式切换、阈值滑块、引用溯源、导出）
├── llm_client.py                 # DeepSeek/OpenAI 兼容接口、流式传输、上下文裁剪、重试、指代继承
├── rag_store.py                  # PDF 断词修复、句界切分、6 张坐标结构表、BM25+LSA 混合检索
├── verify_all.py                 # 一键 4 项自动化校验脚本（离线 + 可选 --live）
├── eval_benchmark_v4.py          # 38 题联网全量评测脚本
├── eval_false_accept_v5.py       # B16–B20 对抗防误纳压测脚本
├── analyze_and_plot_v4.py        # 跨版本指标图表绘制脚本
├── plot_final_report_figs.py     # 闭环链路图与双层防误纳审计图绘制脚本
├── eval_dataset_v2.json          # 30 题标准双类评测集（A01–A15 + B01–B15）
├── eval_paraphrase_v4.json       # 8 题纯中文意译评测集（P01–P08）
├── eval_results_v2.json          # 改前 v0.1.2 实测原始日志
├── eval_results_v4.json          # 改后 v0.1.5 38 题实测原始日志
├── eval_audited_v4.json          # 跨版本人工逐题审计汇总
├── eval_false_accept_v5.json     # B16–B20 对抗防误纳实测日志
├── 启动问答原型_v0.1.bat          # Windows 一键启动网页服务脚本
├── 一键校验评测.bat               # Windows 一键离线校验脚本
├── requirements.txt              # Python 依赖清单
├── .env.example                  # 环境变量配置示例
├── papers/                       # 两篇核心 arXiv 开源论文全文 PDF
└── figures/                      # README 与实验展示高清图表
```

---

## 内置核心论文知识底座

本系统知识库基于以下三篇 SCI 一区文献构建（前两篇完整英文 PDF 已内置于 `papers/`，第三篇提供核心评测维度便签）：

1. **Han Z, Wu Y, Li T, et al.** *An efficient spatial-temporal trajectory planner for autonomous vehicles in unstructured environments.* IEEE Transactions on Intelligent Transportation Systems, 2024, 25(2): 1797–1814. ([arXiv:2208.13160](https://arxiv.org/abs/2208.13160))
2. **Gao Z, Mu Y, Chen C, et al.** *Enhance sample efficiency and robustness of end-to-end urban autonomous driving via semantic masked world model (SEM2).* IEEE Transactions on Intelligent Transportation Systems, 2024, 25(10): 13067–13079. ([arXiv:2210.04017](https://arxiv.org/abs/2210.04017))
3. **Uhm M, Kim J, Ahn S, et al.** *Effectiveness of retrieval augmented generation-based large language models for generating construction safety information.* Automation in Construction, 2025, 170: 105926.

---

## 常见问题排查（FAQ）

- **Q1：打开页面提问提示 `Failed to fetch`？**
  - 请确认没有直接双击 `index.html`，而是通过 `python app.py --open`（或 `启动问答原型_v0.1.bat`）启动服务，在浏览器访问 `http://127.0.0.1:8000` 并保持终端窗口不要关闭。
- **Q2：把控制台网址 `https://platform.deepseek.com` 或 `deepseek-v4.1-flash-1017` 填进了设置栏会报错吗？**
  - 不会。`llm_client.py` 中的 `_resolve_config` 已内置地址与模型别名规范化，会自动映射至官方 `https://api.deepseek.com/v1` 与 `deepseek-flash`。
- **Q3：使用带思考链的模型时回答为空或被截断？**
  - 本项目已将默认生成上限调至 `max_tokens=2200`，若使用思考链更长的自定义推理模型，可在 `llm_client.py` 中适当调大 `max_tokens`。
- **Q4：想换成自己的论文 PDF 知识库怎么做？**
  - 将新的 PDF 放入 `papers/` 并在 `rag_store.py` 的 `_load_corpus` 中注册文档前缀与同义词表，即可复用同一套句界切分与 BM25+LSA 混合检索管线。
