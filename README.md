# 多中心 12 导联心电图跨医院识别：自参照黎曼几何与解耦双分支网络（ECG）

本仓库整理了本项目截至**开发实验全量完成与独立锁定测试集 E 一次性盲测收官**的全部核心代码、实验汇总结果、探索演进过程、参考文献调研以及面向顶刊（目标中科院一区 Top *Expert Systems with Applications*）的**深度学习风格论文写作规范**，供团队同事拉取到本地直接开展论文撰写与图表制作。

---

## 一、快速上手（给同事的 3 分钟阅读顺序）

1. **先定写作风格与红线**：阅读 [`docs/01-writing-guide-dl-style.md`](docs/01-writing-guide-dl-style.md)  
   —— 明确“基线 → 3 个深度学习模块 → 主对比 → 消融 → 鲁棒性与效率”的五步写作套路、去生僻医学词规范、格式禁令及锁定测试集的诚实边界。
2. **查全量已验证数字**：阅读 [`docs/02-core-results-ledger.md`](docs/02-core-results-ledger.md)  
   —— 所有正文数字、表格与图表数据均直接溯源至该账本及 `results/` 下的原始汇总 JSON/Markdown，**无需重跑任何模型或锁定测试集**。
3. **了解创新与找模块过程**：阅读 [`docs/03-research-journey-and-attempts.md`](docs/03-research-journey-and-attempts.md)  
   —— 完整记录项目如何从早期失败尝试一步步筛选出 3 个核心模块、验证客观规律及划定 3 条失效边界。
4. **看标杆论文怎么模仿**：阅读 [`docs/04-references-and-imitation-guide.md`](docs/04-references-and-imitation-guide.md) 及两篇文献综述（`docs/05-*.md`、`docs/06-*.md`）。
5. **在 VS Code 中打开 LaTeX 写作**：进入 `manuscript/`，推荐使用 VS Code 插件 **LaTeX Workshop** + **Tectonic**（或本地 TeX Live）编译 `manuscript/main.tex`。

---

## 二、仓库目录导航

| 目录 / 文件 | 内容说明 |
|---|---|
| `docs/01-writing-guide-dl-style.md` | **论文写作总规范**（深度学习五步框架、去医学术语对照表、格式与用词红线、诚实边界） |
| `docs/02-core-results-ledger.md` | **全量核心实验成绩总账**（7 大家族、大模型对比、消融、5 级扰动、锁定集 8 项检验、参数量与耗时） |
| `docs/03-research-journey-and-attempts.md` | **研究演进、模块探索与全部尝试记录**（含正向突破与阴性/止损尝试归因） |
| `docs/04-references-and-imitation-guide.md` | **顶刊标杆论文模仿对照卡**（Bontinck ESWA、Heo ESWA、Hassoon ESWA、BenchECG/xECG 等） |
| `docs/05-literature-review-biomarkers.md` | 12 导联 PVC 数字标志物文献调研（15 篇代表作与 DOI） |
| `docs/06-literature-review-dl-fusion.md` | 手工/数学标志物与深度学习融合文献调研（10 篇代表作与反例） |
| `docs/07-metrics-and-formulas-reference.md` | **评价指标、12 个核心数学公式（含 LaTeX 源码）与统一符号表** |
| `docs/08-paper-blueprint-figures-and-checklist.md` | **5 图 5 表蓝图、审稿人高频问题标准应答与投稿易漏细节清单** |
| `manuscript/` | LaTeX 论文工程骨架（含 `main.tex` 与第 3 章初稿 `sections/ch3_methods.tex`） |
| `code/core_src/` | 基础数据管道、黎曼几何与基线源码 |
| `code/experiments/` | 各阶段核心模型、消融、5 级扰动、测速与锁定测试集冻结推理脚本 |
| `results/locked_test_e/` | 锁定测试集 E（1,776 条）考前密封预测单原件、终考判定报告与回执 JSON |
| `results/dev_supplements/` | 5 级跨设备扰动、房颤分流与房早工作点、纯半径分层及推理耗时显存实测 |
| `results/dev_batches/` | 开发集各核心批次的 JSON 汇总与 Markdown 结果表 |
| `results/exploration_records/` | 关键批次预登记、探索方案与客观规律审查记录 |

---

## 三、不可触碰的科研红线

1. **锁定测试集 E 严禁重考或调参**：唯一一次外部盲测已完成并封存，所有 8 项预注册检验无论通过与否均须在论文中如实呈现。
2. **Georgia 队列维持永久排除**：0 条读取、0 条评分。
3. **诚实界定黎曼与欧氏的边界**：绝不宣称“干净标准心电上局部黎曼仲裁显著击败欧氏”；核心优势锚定在**单样本自参照跨 7 大家族即插即用大涨、0.22M 轻量化反杀千万级大模型、跨设备 5 级扰动护盾救回 +18–19 pp 与锁定集全员零漂移、未见锁定集零调参 96.7% 室早召回与房颤关闭局部修正跨集显著验证**。
4. **数据 100% 溯源**：正文与图表中的每一个数字均须直接来自 `results/` 内的已核验文件，禁止估算或编造。

---

## 四、本地 LaTeX 编译环境说明

仓库自带 `.vscode/settings.json`（默认调用 `tectonic`，也可切换 `latexmk`/`xelatex`）。在 macOS / Linux 下安装 [Tectonic](https://tectonic-typesetting.github.io/) 后，在 `manuscript/` 目录执行：

```bash
tectonic -X compile main.tex --synctex
```

即可直接编译出 `main.pdf`。*(注：原始医疗心电波形数据及模型权重文件因体积与数据许可协议未上传至公开仓库，需按原公开数据集 PTB-XL、Chapman-Ningbo、CPSC、INCART 官方渠道获取。)*
