# 战略探索备忘录｜从“单病种 10 秒静息室早”跃迁至“基础模型＋多病种三轴黎曼指纹＋户外可穿戴流式流形监测”

- **文档编号**：`20261125-breakthrough-multidisease-wearable.explorer.md`
- **日期**：2026-11-25
- **角色**：探索研究员（Research Explorer）
- **边界声明**：本备忘录严格基于截至 2026-11-25 已核验的冻结开发集 `T/V`（7,112 条，PTB-XL / 绍兴＋宁波 / CPSC 公开 / CPSC 补充，四类标签 `[PVC, PAC, AF, RBBB]` 100% 已知）与 INCART 32 人五折开发证据，以及 2025–2026 年经原文与官方链接核验的顶刊顶会文献撰写；全程未读取、未触碰内部锁定测试集 `E` 与 `Georgia`，未修改任何代码、实验目录或 `项目卡.md`。

---

## 零、执行摘要与痛点根因诊断：为何当前陷入“0.8008 高位但黎曼-欧氏微差”瓶颈

截至 2026-11-24，方案 B 闭环已将跨中心室早主指标推至历史新高：`BiGRU-MT4 (0.5 Hz HP + 生理增强 + 四任务去混淆) + SingleConcatHead(riem40_s20)` 在 `pooled_3main` 6 种子上达到 **`0.8008` AP**（AUROC `0.9372`、Brier `0.0215`、F1@0.5 `0.7273`），显著超越原生 `BiGRU`（`+6.11 pp, p=0.0088, 6/6`）、纯波形 `MT4`（`+3.03 pp, p=0.0140`）、无几何打假对照（`+2.28 pp, p=0.0318`）以及全部 7 个架构家族（`+7.42 ~ +43.39 pp`）。

但在向 *Nature Medicine / npj Digital Medicine / IEEE TBME / MICCAI* 级别的高影响突破迈进时，必须直面三个**结构性而非调参级**的瓶颈根因：

1. **为何 `AP = 0.8008 / AUROC = 0.9372` 很高，而固定阈值 `F1@0.5 = 0.7273` 与召回率偏低？**
   - **两层叠加原因**：
     1. **工作点与跨中心先验偏移错配**：`pooled_3main` 室早患病率仅 `5.78%`（90 / 1,556），且 PTB-XL、绍兴＋宁波、CPSC 的先验患病率与截断率相差 3–5 倍。单温度校准虽能压低 Brier（`0.0215`），但在低患病率任务上，最优 F1 阈值远低于 `0.5`（理论上 $\tau^*_{F1} \approx \text{F1}^* / 2 \approx 0.35\text{–}0.40$），直接硬切 `0.5` 会人为牺牲大量边缘真阳性召回。
     2. **小样本从零训练主干的形态召回天花板**：`BiGRU-MT4` 在每一留一来源折仅从零拟合约 `4,700` 条训练记录，比 2025–2026 年千万级 ECG 基础模型（150 万–1,077 万条）少 3 个数量级，对窄 QRS 束支/流出道起源室早、融合搏、插入性室早等罕见形态表征不足。
2. **为何 5 套顶会黎曼几何（Log-Euclidean、AIRM 真协方差、Huber AIRM、GBWAtt-AIRM、ICML 2026 PHCM/LSM、NeurIPS 2026 3D 偶极子平行移动）在“干净医院 10 秒静息 ECG”上都只温和领先欧氏（`+0.1 ~ +0.6 pp, p > 0.3`）？**
   - **这是一条不可绕过的微分几何定理，而非实现不够精巧**：在医院标准仰卧位、湿凝胶 Ag/AgCl 电极、10 秒静态平稳记录中，单条记录内的所有心搏均落在该患者平稳窦性基线 $M_{\text{rec}}$ 的极小测地球 $B_\varepsilon(M_{\text{rec}})$ 内（$\varepsilon \ll 1$）。对任意光滑黎曼流形 $(\mathcal{M}, g)$，在局部小邻域内 Taylor 展开满足 $d_g(P_k, M_{\text{rec}}) = \|P_k - M_{\text{rec}}\|_{M_{\text{rec}}} + O(\varepsilon^2)$——**局部必然近似平坦欧氏**！只要我们把自己锁在“干净 10 秒静态医院心电 + 仅比较记录内局部离散度（Axis 1）”的盒子里，无论换哪种静态 SPD 度量，都只能拿到 `+0.1 ~ +0.6 pp` 的温和微优与校准收益。
   - **真正不可否认的 `Riemannian >> Euclidean`（`+5 ~ +30 pp, p < 0.001`）护城河在哪里？** 在**大测地偏移与群作用（Large-Displacement & Group-Action）机制**中，即欧氏线性空间在数学上必然崩塌的三大真实场景：
     - **机制 I（跨中心/跨患者前向模型偏移 — 多病种绝对流形位置 Axis 2）**：不同医院、胸廓解剖与电极贴附偏差对心电协方差施加的是全局线性前向混合作用 $C \mapsto A C A^\top$（$A \in GL(d)$）。在需要绝对流形坐标的持久性传导/结构/缺血疾病（RBBB、LBBB、MI、LVH、ST-T 缺血）上，欧氏中心化会破坏正定锥与导联耦合，而黎曼重中心化＋Wasserstein-Procrustes 对齐（`SPDAlign`, 2026-10；`CorBN`, MICCAI 2026）可在流形上精确消去前向模型偏移。
     - **机制 II（长程动态与户外可穿戴非平稳流 — 干电极阻抗漂移 $D(t)$ + 体位/衣物旋转 $W(t)$）**：运动出汗导致逐导联阻抗独立漂移 $D(t) \in \mathrm{Diag}_+(d)$，弯腰/攀爬/翻身/背负背包导致电极-心脏空间耦合旋转 $W(t) \in GL(d)$。欧氏模板在 $D(t), W(t)$ 下全面失真报警，而**流式双时间尺度 SPD 测地滤波（`StreamSPD`）** 对增益漂移与仿射旋转严格保持几何不变性。
     - **机制 III（千万级 ECG 基础模型 + 黎曼几何测试时自适应与校准）**：把千万级预训练基础模型的波形表征极限与无监督黎曼几何异常/对齐机制结合，同时打穿“精度/F1/召回天花板”与“跨中心分布漂移”。
3. **为何 CPSC 10 秒切片存在经验上限？**
   - `cpsc_public` 原始记录中 `69.7%` 超过 `10.5 s`，前 3 例 RBBB / 前 4 例补充批 PAC 假阳性呈现经典早搏＋完全代偿间歇与极高空间偏离（`airm_max = 1.6–2.1`）。这意味着在**冻结 10 秒单病种室早切片**上继续微调 Stage 2 已逼近标签/截断噪声天花板；真正的科学跃迁必须同步打开**基础模型表征、多病种三轴联合、以及长程动态/可穿戴验证**三条大通道。

---

## 一、三大非重叠高影响突破升级方向（问题 1 深度解答）

以下三个方向严格避开全部已证伪微调（`SCORE` 头融合、Huber 收缩、冻结 `hb` 上 `GBWAtt`、线性解耦融合、简单混淆元门控、以及干净静息 10 秒记录上的静态标量度量替换），按**相邻高确定性突破 → 换机制建立黎曼护城河 → 大胆范式跃迁**排布，全部锚定经核验的 2025–2026 顶刊顶会文献。

### 总览对比表

| 维度 | 方向 1（相邻突破）：千万级 ECG 基础模型＋黎曼商流形适配器＋先验感知工作点校准（`FM-Riem-Cal`） | 方向 2（机制转换）：多病种三轴黎曼心脏指纹＋`SPDAlign`/`CorBN` SQI 门控几何测试时自适应（`Riem-TTA-3Axis`） | 方向 3（范式跃迁）：无 R 峰连续流式 SPD 流形滤波＋双层超低功耗端-云可穿戴架构（`StreamSPD-Wearable`） |
|---|---|---|---|
| **直击的核心痛点** | ① `BiGRU` 从零训 4.7k 条导致的形态召回上限；② `F1@0.5=0.7273` 低召回错配；③ 验证黎曼标志物在千万级基础模型上仍有独立显著增益 | ① 干净单病种室早局部小邻域导致“黎曼≈欧氏”；② 跨医院前向模型/胸廓/贴附偏移导致持续性病种（RBBB/MI/LVH）泛化塌陷 | ① 10 秒静息切片与 R 峰依赖在运动/可穿戴场景彻底失效；② 干电极出汗阻抗漂移＋体位旋转引起欧氏误报雪崩；③ 可穿戴设备功耗与带宽瓶颈 |
| **核心 2025–2026 核验文献** | **ECGFounder** (*NEJM AI* 2025, `10.1056/AIoa2401033`)；**xECG / BenchECG** (*npj Digital Medicine* 2026, `10.1038/s41746-026-03196-y`)；**ECG-FM** (*JAMIA Open* 2025, `10.1093/jamiaopen/ooaf122`)；**HuBERT-ECG** (medRxiv 2025–2026) | **SPDAlign** (Li et al., `arXiv:2610.06315`, 2026-10)；**CorBN** (Yang et al., **MICCAI 2026**, LNCS 16894)；**BeatRhythm-TTA** (Jiang et al., **MICCAI 2026**, `arXiv:2608.23347`)；**PHCM/LSM** (Chen et al., **ICML 2026**, `arXiv:2605.19073`) | **Direct-to-Physician Ambulatory ECG AI** (Johnson et al., *Nature Medicine* 2025, `10.1038/s41591-025-03516-x`)；**Online Riemannian Hypergraph TTA** (`arXiv:2608.16134`, 2026-08)；**EQUAL Trial** (*JACC* 2026, `10.1016/j.jacc.2025.11.032`)；**Covariance Pooling Riemannian Theory** (**ICLR 2025**) |
| **预期精度与护城河跃升** | `pooled_3main` 室早 AP `0.8008 → 0.84–0.87+`；`F1` `0.7273 → 0.80+`；证明黎曼在 10M-FM 上仍显著 `+1.0–2.5 pp` | 四病种 `[PVC,PAC,AF,RBBB]` + PTB-XL `[MI,CD,HYP,STTC]` 跨中心宏 AP 显著跃升，**且在 Axis 2 病种与导联/体位扰动下建立不可否认的 `Riemannian > Euclidean`（`+3 ~ +12 pp, p < 0.001`）** | 3–4 导联长程动态与 NSTDB/体位/阻抗漂移下，事件级 AP/F1 领先流式欧氏 **`≥ +5 ~ +15 pp (p < 0.001)`**；MCU 端 `< 1 ms / < 5 mW` 触发并削减 `90–98%` 无线/云端唤醒功耗 |
| **LJ 48GB GPU 算力成本** | 低：`~1–2 GPU 小时`（冻结表征提取 `< 10 min` + LoRA/Stage-2 6 种子 `45–90 min`） | 中：`~2–3 GPU 小时`（CPU 特征 `20 min` + 多病种 6 种子 LOSO 与 TTA `2–3 h`） | 中：`~0.5–1 h CPU`（INCART/MIT-BIH/NSTDB/CPSC2021/LTSTDB 流式基准）＋ `2–4 GPU 小时`（双层混合模型） |
| **建议优先级** | **P0（立即可在开发 T/V 跑 2 小时快验，直接拉爆精度与 F1）** | **P0（紧接并行，在现有 4 类标签开发集＋PTB-XL 立即坐实 `Riemannian >> Euclidean` 护城河）** | **P1（2 阶段路线核心，把论文天花板从单中心方法提升至 *Nature Medicine / npj Digital Medicine* 旗舰产品级突破）** |

---

### 方向 1（相邻突破）：千万级 ECG 基础模型＋黎曼商流形适配器＋先验感知工作点校准（`FM-Riem-Cal`）

#### 1. 经核验的 2025–2026 顶刊文献
1. **ECGFounder** — Jun Li, Shenda Hong 等，*An Electrocardiogram Foundation Model Built on over 10 Million Recordings with External Evaluation across Multiple Domains*，***NEJM AI***（Vol. 2, No. 7, July 2025），DOI：[10.1056/AIoa2401033](https://doi.org/10.1056/AIoa2401033)，官方权重与代码：[PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder)。在 Harvard-Emory ECG 数据库（HEEDB，**10,771,552 条** ECG、181.8 万受试者、150 类临床诊断）上预训练，**原生同时支持 12 导联与单/少导联（可穿戴兼容）**。
   - **关键防泄漏审计**：ECGFounder 的预训练库为 Harvard-Emory 临床库（HEEDB），与我们的开发三源（PTB-XL、绍兴＋宁波、CPSC）**零数据重叠**，满足最严格的跨中心零泄漏协议！
2. **BenchECG & xECG** — Riccardo Lunelli, Angus Nicolson, Clemens Dlaska 等，*BenchECG and xECG: a benchmark and baseline for ECG foundation models*，***npj Digital Medicine***（2026），DOI：[10.1038/s41746-026-03196-y](https://doi.org/10.1038/s41746-026-03196-y)，预印本：[arXiv:2509.10151](https://arxiv.org/abs/2509.10151)，官方仓库：[dlaskalab/bench-xecg](https://github.com/dlaskalab/bench-xecg)。基于双向 xLSTM + SimDINOv2 自监督预训练，同时覆盖医院 12 导联与动态/腕戴场景，推理显存远低于纯 Transformer。
3. **ECG-FM** — Kaden McKeen, Bo Wang 等，*ECG-FM: an open electrocardiogram foundation model*，***JAMIA Open***（Vol. 8, Issue 5, Oct 2025, `ooaf122`），DOI：[10.1093/jamiaopen/ooaf122](https://doi.org/10.1093/jamiaopen/ooaf122)（[arXiv:2408.05178](https://arxiv.org/abs/2408.05178)）。基于 150 万条临床 ECG 的掩码重建＋对比混合自监督 Transformer（MIMIC-IV / UHN 预训练，须确认所选权重未含 PTB-XL/CPSC）。
4. **HuBERT-ECG** — Edoardo Coppola 等，*HuBERT-ECG as a self-supervised foundation model for broad and scalable cardiac applications*（medRxiv 2024–2026 持续更新），官方代码与权重：[Edoar-do/HuBERT-ECG](https://github.com/Edoar-do/HuBERT-ECG)（910 万条 12 导联 ECG，164 类心脏疾病；使用前须核对预训练清单是否包含 PTB-XL/Chapman/CPSC，若包含则仅作外部参照、主验证锁死零重叠的 `ECGFounder` 与 `xECG`）。
5. **K-MERL（扩展参照）** — *Knowledge-enhanced Multimodal ECG Representation Learning with Arbitrary-Lead Inputs*，**EMNLP 2025 Findings**，[arXiv:2502.17900](https://arxiv.org/abs/2502.17900)，任意导联输入多模态预训练框架。

#### 2. 理论与机制优势（为何能同时打穿 `0.8008` 精度线、`0.7273` F1 线，并放大论文叙事）
1. **解决“小样本从零训练”的表征天花板**：现有 `BiGRU-MT4` 仅见 `~4,700` 条训练心电，难以覆盖罕见形态室早（如间隔部/束支起源窄 QRS 室早、房室交界区逸搏混淆）。`ECGFounder`（Net1D，1,077 万条监督预训练）与 `xECG`（双向 xLSTM，自监督预训练）提供了**跨千万级人群的心脏电生理先验表征**，只需在冻结特征上做轻量 LoRA（rank $r=8$，仅 `<0.5%` 参数）＋ 4 任务 `[PVC, PAC, AF, RBBB]` 微调，即可大幅抬升长尾室早召回率。
2. **为何黎曼数字标志物在 10M-FM 上依然不可替代？**
   - 所有主流 ECG 基础模型（`ECGFounder`, `xECG`, `ECG-FM`）本质上都是**跨样本、逐导联振幅敏感的欧氏特征提取器**，缺乏显式的**记录内自参照非欧氏空间离群度（Axis 1）**与**逐导联正增益/仿射严格不变性**。
   - 当我们把冻结或 LoRA 微调后的 `ECGFounder / xECG` 全局＋时序 token 表征 $h_{\text{FM}}$ 与我们的黎曼商流形标志物（`riem40_s20` / `corr40_lsm` + 60 维形态-节律耦合）经残差拼接头 `SingleConcatHead` 融合，并在增益缩放（0.5×–2.0×）与导联混合扰动下同步评测：
     - 若黎曼标志物**即使叠加在 1,077 万条预训练的 *NEJM AI* 基础模型之上**，仍能带来跨中心统计显著的 AP / Brier 净增与扰动鲁棒性保护，论文的学术定位将直接从“小模型 `BiGRU` 加特征”跃升为 **“千万级 ECG 基础模型的即插即用无监督几何校准与鲁棒护盾（Plug-and-Play Geometric Guardrail for ECG Foundation Models）”**！
3. **根治 `F1@0.5 = 0.7273` 的系统性工作点校准方案（零测试泄漏）**：
   - 在每折仅用非目标源验证集 $V_{\text{non-target}}$ 完成两步校准：
     - **Step A（温度＋截距双参数校准 / Prior-Aware Platt Calibration）**：除温度 $T$ 外，引入非对称代价或目标工作点校准，使输出概率精确对齐实际阳性率。
     - **Step B（嵌套验证集 Expected-F1 最优阈值 $\tau^*_{V}$ ＋ 临床双工作点报告）**：同步报告①固定 `F1@0.5`、②零泄漏验证集锁定阈值 `F1@τ*_V`（理论上在 `5.8%` 患病率下可将召回率由 `~62%` 提升至 `~78–83%`，`F1` 跃升 `+5 ~ +8 pp`）、③高敏感筛查工作点 `Sensitivity@95%Spec` 与 `Specificity@90%Sens`（贴合 *Nature Medicine / NEJM AI* 临床汇报规范）。

#### 3. 具体代码与数据接点（零侵入接入）
- **数据接点**：直接读取现有冻结开发集 `T/V`（7,112 条，12 导联，100 Hz，须按各基础模型要求上采样至 `500 Hz`：`ECGFounder` 接受 `(12, 5000)` 500 Hz，`xECG` 接受 100/250 Hz 见官方预处理；**重采样仅在每条记录内部用零相位 `scipy.signal.resample_poly` 执行，零跨记录泄漏**）。
- **几何特征接点**：直接复用已缓存且核验无误的 `.scratch/20261123-riem-component-shrinkage-6seed/feat_cache_shrinkage.npz`（`riem_full40_s20`, `euc_full40_s20`）与 `.scratch/20261124-phcm-and-dipole-crosscov-6seed/features.npz`（`corr40_lsm`, `corr40_euc_low`），以及 [riemann.py](<REPO_ROOT>/riemann-ecg/src/riemann.py#L43-L112) 的双精度矩阵运算。
- **训练协议接点**：沿用 6 确定性种子 `101–106`、三折 LOSO、4 任务 `[PVC, PAC, AF, RBBB]` 监督、10,000 次患者分组配对 Bootstrap 与 `SingleConcatHead` 框架；必配 `fm_s1_base`、`fm_s2_global_only`（打假）、`fm_concat_euc40`（同构欧氏）与 `fm_concat_riem40 / lsm`（黎曼）四臂正面对照。

#### 4. LJ 48GB GPU 算力估算与严格证伪条件
- **算力估算**：`ECGFounder` 权重下载与零重叠核对 `15 min`；7,112 条 500 Hz 特征缓存单卡提取 `< 8 min`；冻结线性/LoRA Stage 1（6 种子 × 3 折）约 `60–90 GPU min`；Stage 2 几何拼接与校准 `< 15 GPU min`。总计 **`< 2 GPU 小时`**。
- **确认标准（`confirm_if`）**：① 确认所选基础模型预训练语料与 `PTB-XL / Chapman-Ningbo / CPSC / E / Georgia` **严格零重叠**；② `FM + Riem` 在 `pooled_3main` 6 种子上达到 AP **`≥ 0.835`**（超越当前最优 `0.8008` 至少 `+3.4 pp`）、`F1@τ*_V ≥ 0.79`（且 `F1@0.5 ≥ 0.76`）；③ `FM + Riem` 相对 `FM-only` 与 `FM + sham` 均保持统计显著正增益（`≥ +1.0 pp, p < 0.05, ≥ 5/6 种子`）且增益/仿射扰动下衰减显著低于纯 `FM`。
- **证伪标准（`falsify_if`）**：若零重叠 `ECGFounder` 与 `xECG` 均未能超越现有 `BiGRU-MT4 + riem40_s20`（`0.8008`），或在强基础模型上接入黎曼特征相对 `FM + sham` 净增 `< +0.3 pp`（正向种子 `< 4/6`）且扰动下也无保护收益，则证伪“在静息 10 秒单病种室早上叠加基础模型即可形成双赢突破”，立即把主战场全面转向方向 2 与方向 3。

---

### 方向 2（机制转换）：多病种三轴黎曼心脏指纹＋`SPDAlign`/`CorBN` SQI 门控几何测试时自适应（`Riem-TTA-3Axis`）

#### 1. 经核验的 2025–2026 顶刊顶会文献
1. **SPDAlign** — Shanglin Li, Shiwen Chu, Okan Koç, Chenyu Liu, Qibin Zhao, Motoaki Kawanabe, Mitsuo Kawato, Yi Ding，*SPDAlign: Interpretable Riemannian Alignment for EEG Forward Modeling Shifts*，**arXiv:2610.06315**（2026 年 10 月公开，[arXiv:2610.06315](https://arxiv.org/abs/2610.06315)）。理论证明生物电前向传递模型偏移（解剖几何/电极贴附差异）在 SPD 流形上等价于线性同余变换，提出通过**域内 Fréchet 均值对齐＋切空间 Wasserstein-Procrustes 正交旋转校正**实现无需目标域标签的可解释无监督域对齐。
2. **CorBN** — Jiarui Yang, Chen Hu, Tianyang Xu, Cong Hu, Tao Zhou, Xiao-Jun Wu, Rui Wang，*Riemannian Batch Normalization on Correlation Manifolds for EEG Decoding*，**MICCAI 2026**（LNCS Vol. 16894, pp. 491–501），官方代码：[JiaruiYang-AI/CorBN](https://github.com/JiaruiYang-AI/CorBN)。基于全秩相关流形 $\mathrm{Cor}^+(d)$ 的 Lie 群与 Off-Log Metric 结构构建内蕴相关矩阵批归一化（Fréchet 均值平移＋切空间尺度归一＋可学习流形偏置），彻底解决逐通道增益漂移与跨中心训练分布偏移。
3. **BeatRhythm-TTA** — Wenhan Jiang, Zhipeng Deng, Jiale Zhou, Haolin Wang, Yafei Ou, Yefeng Zheng，*Test-Time Adaptation for ECG Classification via SQI-Gated Self-Training and Beat-Rhythm Consistency*，**MICCAI 2026**，预印本：[arXiv:2608.23347](https://arxiv.org/abs/2608.23347)，官方代码：[Vincent-Wenhan/BeatRhythm-TTA](https://github.com/Vincent-Wenhan/BeatRhythm-TTA)。在 `PTB-XL → CPSC2018 / Georgia` 跨中心协议上验证了基于信号质量指数（SQI）门控与搏-节律双层一致性的 ECG 测试时自适应，防止噪声样本拖垮在线参数更新。
4. **CorNets (PHCM / LSM)** — Ziheng Chen, Xiaojun Wu, Bernhard Schölkopf, Nicu Sebe，*Riemannian Networks over Full-Rank Correlation Matrices*，**ICML 2026**（PMLR v306, [arXiv:2605.19073](https://arxiv.org/abs/2605.19073)）。

#### 2. 理论与机制优势（如何建立不可否认、统计显著的 `Riemannian >> Euclidean` 护城河）
这是本备忘录在**几何理论层面最核心的破局点**：
- **为什么过去 5 批在干净短记录上“黎曼 ≈ 欧氏”？** 因为单病种室早只用到了**轴 1（记录内局部离散度）**，每条记录都在自己的中心 $M_{\text{rec}}$ 附近做小扰动展开，曲率效应被 $O(\varepsilon^2)$ 抹平。
- **机制转换的核心**：当任务扩展到**多病种跨中心联合诊断**（不仅检出阵发异位 `PVC`，还同步诊断持续性传导/结构/缺血病 `RBBB / LBBB / MI / LVH / STTC` 与节律病 `AF / PAC`），持续性病种的判别完全依赖**轴 2（绝对 SPD/相关流形坐标 $M_{\text{QRS}}, M_{\text{STT}}$ 与去极化-复极化测地距 $\delta_R(M_{\text{QRS}}, M_{\text{STT}})$）**。
- 在**跨医院 LOSO**（尤其是存在不同心电图机滤波、不同胸导联贴附习惯、不同人群胸廓体型，或模拟少导联/体位偏转时），目标医院 $t$ 与源医院 $s$ 的心脏电偶极子前向矩阵满足 $X^{(t)} = A_{s\to t} X^{(s)}$（$A_{s\to t} \in GL(d)$），使 SPD 流形上的整体分布发生同余漂移：
  $$M_i^{(t)} = A_{s\to t}\, M_i^{(s)}\, A_{s\to t}^\top \quad (\text{大尺度非欧氏测地漂移，不再是小邻域！})$$
- **三步无监督几何测试时对齐（`SPDAlign + CorBN + SQI-Gate`，全程零目标标签）**：
  1. **SQI 质量门控（借鉴 BeatRhythm-TTA, MICCAI 2026）**：对未见目标医院的测试流计算无监督信号质量门控 $q_i \in [0, 1]$（基于 QRS 能量集中度、基线漂移比与每搏 SPD 条件数），仅允许高质量记录参与目标域流形统计估计，防止脏样本污染流形中心。
  2. **域级黎曼重中心化＋Wasserstein-Procrustes 旋转对齐（借鉴 SPDAlign 2026-10 & CorBN MICCAI 2026）**：
     - 对源域 $s$ 与目标域 $t$ 分别求 SQI 加权 Karcher 均值 $\bar{M}_s, \bar{M}_t \in \mathcal{S}_{++}^8$（相关支路用 `CorBN` OLM/LSM 均值），执行严格同余白化：
       $$\tilde{M}_i^{(t)} = \bar{M}_t^{-1/2} M_i^{(t)} \bar{M}_t^{-1/2} \in \mathcal{S}_{++}^8$$
     - 由于同余白化后仍差一个全局正交旋转 $Q \in O(8)$（对应两家医院胸导联解剖角或电极阵列整体旋转），在单位阵切空间 $T_I\mathcal{S}_{++}^8$ 上求解 **Wasserstein-Procrustes 最优传输正交矩阵** $Q^* = \arg\min_{Q\in O(d)} W_2^2\bigl(Q \mathcal{T}_t Q^\top,\, \mathcal{T}_s\bigr)$，得完全对齐的绝对流形坐标 $\hat{M}_i^{(t)} = Q^* \tilde{M}_i^{(t)} Q^{*\top}$！
  3. **三轴联合指纹与双层一致性读出**：
     - **轴 1（记录内异位离散度）**：现有 `riem40 / corr40_lsm`（专攻 `PVC`、差传 `PAC`、T 波电交替）；
     - **轴 2（`SPDAlign` 对齐后绝对 QRS & ST-T 切坐标＋内蕴空间 QRS–ST-T 测地距 $\delta_R(\hat{M}_{\text{QRS}}, \hat{M}_{\text{STT}})$）**：专攻 `RBBB / LBBB / MI / LVH / STTC`；
     - **轴 3（相对对数 RR 序列与 3D Poincaré 延迟嵌入 SPD 协方差 $C_{\text{RR}} \in \mathcal{S}_{++}^3$）**：专攻 `AF / PAC / AVB`。
- **为何此处欧氏必败、黎曼必胜？**
  - 匹配欧氏对照（在原始矩阵空间做逐元素均值减法 $M_i - \bar{M}_t$ 与标准差缩放，或仅对波形做通道 Z-score）：① 矩阵减法会直接把对称阵拉出 SPD 正定锥；② 通道 Z-score 无法消去非对角前向混合 $A_{s\to t}$，在跨中心 `RBBB / MI / LVH` 与电极偏转测试下出现显著精度断崖；③ 黎曼 `SPDAlign + CorBN` 在数学上精确消去 $GL(d)$ 同余漂移，把跨医院大尺度非欧氏几何偏移折叠回统一流形原点！

#### 3. 具体代码与数据接点
- **立即可用的多病种冻结开发数据**：无需任何新数据下载即可先启动 Phase 2A——现有冻结 7,112 条 `T/V` 已具备 **`[PVC, PAC, AF, RBBB]` 四类 100% 已知标签**（横跨三轴：`PVC`=轴 1+3，`RBBB`=轴 2，`AF`=轴 3，`PAC`=轴 3+低轴 1）！随后在 Phase 2B 扩展到 **PTB-XL 官方 5 超类 `[NORM, MI, STTC, CD, HYP]`**（`physionet.org/content/ptb-xl`, DOI `10.13026/kfzx-aw45`）的跨采集设备（Schiller vs Mortara 等记录仪/站点留一分组）验证。
- **代码接点**：基于 [riemann.py](<REPO_ROOT>/riemann-ecg/src/riemann.py#L59-L112) 的 `mean_riemann`、`recenter`、`tangent_space` 与 [dprobe_features.py](<REPO_ROOT>/riemann-ecg/src/dprobe_features.py#L41-L63) 的记录级 `center`（目前代码已经算出了每条记录的 `center` 矩阵却在 PVC 单病种里丢弃了它的绝对位置信息！），直接补齐 `M_QRS`、`M_STT`、`delta_R(M_QRS, M_STT)` 与 `SPDAlign` 对齐模块，零重写底层切搏管道。

#### 4. LJ 48GB GPU 算力估算与严格证伪条件
- **算力估算**：7,112 条记录三轴矩阵与 `SPDAlign` 预计算在 LJ 16 核 CPU 上 `< 20 min`；四病种 `[PVC, PAC, AF, RBBB]` 6 种子 × 3 折 LOSO + 电极偏转/增益漂移/跨中心 TTA 评估约 `2–3 GPU 小时`。
- **确认标准（`confirm_if`）**：① 四病种跨中心宏平均 AP（尤其轴 2 的 `RBBB` 与 PTB-XL 的 `MI/CD/HYP/STTC`）在 `SPDAlign + CorBN` 黎曼几何下，相对严格同维欧氏对齐对照（欧氏矩阵均值-方差对齐＋通道 Z-score）取得统计显著优势：**干净跨中心 `≥ +1.5 pp`（`p < 0.01, ≥ 5/6 种子`）**，且在跨中心电极位置偏转/增益漂移压力测试下优势扩大至 **`≥ +4.0 pp`（`p < 0.001`）**；② 同时保持单病种 `PVC` AP 不劣于 `0.8008`。
- **证伪标准（`falsify_if`）**：若在包含持续性传导/缺血疾病（`RBBB / MI / CD / HYP`）的跨医院与跨设备分组上，`SPDAlign + CorBN` 相对同维欧氏中心化/标准化的宏平均 AP 优势仍 `< +0.5 pp`（或 `p ≥ 0.05`、正向种子 `< 4/6`），则证伪“跨中心多病种绝对位置对齐可打开显著黎曼-欧氏差距”，聚焦方向 3 的非平稳动态可穿戴流式场景。

---

### 方向 3（范式跃迁）：无 R 峰连续流式 SPD 流形滤波＋双层超低功耗端-云可穿戴架构（`StreamSPD-Wearable`）

#### 1. 经核验的 2025–2026 顶刊顶会文献
1. **Ambulatory Direct-to-Physician ECG AI** — Linda S. Johnson 等，*Artificial intelligence for direct-to-physician reporting of ambulatory electrocardiography*，***Nature Medicine***（2025），DOI：[10.1038/s41591-025-03516-x](https://doi.org/10.1038/s41591-025-03516-x)。在超大规模真实长程动态 ECG 记录上验证了 AI 直出医师级报告的临床可行性，确立了“长程动态监测自动化”是当前心血管数字医学的核心主战场。
2. **Online Streaming Riemannian TTA** — *Multi-Feature Riemannian Hypergraph for Online Test-Time Adaptation of Motor Imagery Brain-Computer Interface*，**arXiv:2608.16134**（2026 年 8 月，[arXiv:2608.16134](https://arxiv.org/abs/2608.16134)）。提出维护滑动 FIFO 缓冲池的在线流式黎曼协方差对齐框架，解决了非平稳长程生理信号跨时段漂移的实时解码难题。
3. **Matrix-Function Normalization & Riemannian Classifiers** — *Understanding Matrix Function Normalizations in Covariance Pooling through the Lens of Riemannian Geometry*，**ICLR 2025**（[OpenReview / ICLR 2025](https://openreview.net/)）。证明矩阵幂/对数规范化隐式等价于 SPD 流形上的内蕴黎曼分类器，为轻量化闭式矩阵运算替代重型神经网络提供了严格理论背书。
4. **Wearable ECG Clinical Trial Benchmark** — Nicole van Steijn 等，*Enhanced Detection and Prompt Diagnosis of Atrial Fibrillation Using Apple Watch: A Randomized Controlled Trial (EQUAL Trial)*，***JACC***（2026 年 1 月上线），DOI：[10.1016/j.jacc.2025.11.032](https://doi.org/10.1016/j.jacc.2025.11.032)——证实了可穿戴 ECG 的高临床价值，同时也凸显了单导联手表仅限于 AF 筛查、无法覆盖室性心律失常/缺血/运动伪影抑制的空白地带。

#### 2. 理论与机制优势（彻底跳出“10 秒静息＋脆弱 R 峰检测”范式）
面向 24 小时动态 Holter 与户外运动/高海拔/应急多导联可穿戴设备（$d \in \{3, 4\}$ 独立导联胸贴或智能背心），提出**无 R 峰、双时间尺度流式 SPD 测地滤波（`StreamSPD`）**：

1. **无 R 峰滑动窗时间延迟增广 SPD 流**：
   - 放弃依赖易在运动中崩塌的 R 峰检测器，改用极短滑动窗（窗长 $W = 0.30\text{ s}$，步长 $\Delta = 0.05\text{ s}$）直接计算多导联协方差/相关矩阵 $C_t \in \mathcal{S}_{++}^d$（对 2–3 导联可选配 1 阶时间差分或 $\tau=30\text{ ms}$ 延迟增广成 $2d \times 2d$ 相空间协方差 $\tilde{C}_t$，同步捕获波形斜率与空间偶极子相位）。
2. **质量与异常双门控的在线测地指数移动平均（Online Geodesic EMA）**：
   - 维护个体实时动态生理基线 $M_t \in \mathcal{S}_{++}^d$，每步仅需一次极小 $3\times 3$ 或 $4\times 4$ 矩阵的闭式 AIRM 测地插值（Riccati 几何均值）：
     $$M_t = M_{t-1} \#_{\eta_t} C_t \;=\; M_{t-1}^{1/2}\!\left(M_{t-1}^{-1/2} C_t M_{t-1}^{-1/2}\right)^{\eta_t} M_{t-1}^{1/2}$$
     其中自适应流形步长 $\eta_t$ 受**几何信号质量门控 `Geo-SQI`** 与 **事件异常门控**双重保护：
     $$\eta_t = \eta_0 \cdot \mathbb{I}\!\bigl[\text{Geo-SQI}(C_t) = 1\bigr] \cdot \exp\!\left(-\frac{\delta_R^2(C_t, M_{t-1})}{2\sigma_{\text{evt}}^2}\right)$$
   - **三类物理变化的精确数学分离**：
     - **慢变物理漂移（出汗阻抗变化 $D(t)$、爬坡体位与衣物位移 $W(t)$、心率缓升）**：时间常数 $15\text{–}60\text{ s}$，被 $M_t$ 沿测地线平滑吸收，且对瞬时阻抗缩放/仿射旋转严格保持 $\delta_R(W C_t W^\top, W M_t W^\top) \equiv \delta_R(C_t, M_t)$，**零误报**；
     - **快变病理事件（孤立/成对室早 PVC、非持续室速 NSVT、急性缺血 ST 阶跃、阵发房颤 PAF 起始）**：相对当前流形基线 $M_t$ 产生尖锐且谱结构良态的测地跳变 $\delta_R(C_t, M_t) > \tau_{\text{trig}}$，毫秒级触发捕获；
     - **剧烈运动伪影与电极脱落**：产生极端特征值秩塌陷（$\kappa(C_t) = \lambda_{\max}/\lambda_{\min} \gg 10^4$）、行列式奇异跳变（$\log\det C_t$ 剧烈饱和或归零）以及高频肌电占比暴增，`Geo-SQI` 瞬时置 0，冻结 $M_t$ 更新（$\eta_t = 0$），**绝不污染个体基线**！
3. **双层端-云超低功耗协同架构**：
   - **Tier-1（MCU 端全天候守卫）**：$3\times 3$ 矩阵特征分解仅需 `~800–2,000 FLOPs`，在普通 64 MHz ARM Cortex-M4F 上单窗耗时 **`< 0.2 ms`**、均功耗 **`< 1–5 mW`**、RAM 占用 **`< 16 KB`**；
   - **Tier-2（按需唤醒深度模型）**：仅在 Tier-1 检出有效流形事件窗时，才上传 10–30 秒片段或唤醒手机/云端 `ECGFounder / BiGRU-MT4` 做精确多病种分型与医师级报告——无线传输与深度推理能耗直降 **`90–98%`**！

#### 3. 具体代码与数据接点
- **公开动态/噪声/可穿戴基准（100% 开源可直下，严守零泄漏）**：
  1. **INCART 12 导联 30 分钟动态库**（已在项目 `src/dprobe_incart.py` 接入，DOI `10.13026/C2V88N`，抽取 3/4 导联子集测试 PVC 流式触发）；
  2. **MIT-BIH 心律失常库（`mitdb`）＋ MIT-BIH 噪声压力测试库（`nstdb`）**（DOI `10.13026/C2F305` & `10.13026/C2HS3T`：提供真实录制的**电极运动伪影 `em`、肌电伪影 `ma`、基线漂移 `bw`**，在 `SNR = 24, 18, 12, 6, 0 dB` 下做最残酷的流式黎曼 vs 欧氏对决）；
  3. **Long-Term ST Database（`ltstdb`）**（DOI `10.13026/C2G01T`，86 条 21–24 小时动态记录，**同时标注了真实缺血性 ST 改变与体位改变引起的非缺血性 ST 假偏移**——堪称检验流式黎曼体位不变性的医学金标准！）；
  4. **CPSC 2021 阵发房颤动态库**（DOI `10.13026/h37m-r024`，检验长程 PAF 起止切换）；
  5. **BUT QDB 可穿戴 ECG 质量＋三轴加速度计库**（DOI `10.13026/kah4-0w24`，专门验证 `Geo-SQI` 运动伪影门控）。
- **代码接点**：在 [riemann.py](<REPO_ROOT>/riemann-ecg/src/riemann.py) 基础上新增 3×3/4×4 闭式流式测地更新与 `Geo-SQI` 基准脚本，先对接现有的 `dprobe_incart.py` 32 人五折管道跑通端到端流式验证。

#### 4. LJ 算力估算与严格证伪条件
- **算力估算**：INCART + MIT-BIH/NSTDB + CPSC2021 + LTSTDB 公开数据流式仿真与欧氏对照可在 LJ 多核 CPU 上 `~40–60 min` 完成；叠加 Tier-2 深度复判约 `2–4 GPU 小时`。
- **确认标准（`confirm_if`）**：① 在 3–4 导联 + 真实 `nstdb` 电极运动/肌电噪声 + 时变干电极阻抗漂移（0.3×–3.0×）＋体位仿射旋转组合压力测试下，`StreamSPD` 相对同窗长流式欧氏协方差/波形模板基线取得压倒性统计显著优势：**事件级 AP / F1 领先 `≥ +5.0 pp`（患者配对 `p < 0.001`）**；② 在 `ltstdb` 上对“体位假 ST 偏移”的误报抑制显著优于欧氏（误报率降低 `≥ 40%`）；③ 单核 CPU / Cortex-M4 FLOPs 实测 `< 1 ms/窗`，在保持 `≥ 95%` 事件级召回率下实现 `≥ 85%` 的云端/深度推理唤醒削减。
- **证伪标准（`falsify_if`）**：若在 `nstdb` 低信噪比（`SNR ≤ 6 dB`）或真实体位漂移下，`Geo-SQI` 无法有效区分电极脱落与室早导致每日假唤醒 `> 30%` 时间片，或 `StreamSPD` 相对流式欧氏协方差的优势 `< +2.0 pp`（`p ≥ 0.01`），则证伪纯无 R 峰滑动窗流式路线，须改用加速度计/电极阻抗多模态联合门控。

---

## 二、超越室早的多病种诊断扩展：三轴黎曼心脏数字标志物全景图（问题 2 深度解答）

现有单病种室早研究只开发了黎曼流形表达能力的 **1/3（仅轴 1）**。从心脏电生理第一性原理出发，几乎所有体表多导联心电异常都可以无损分解到**正交互补的三条黎曼几何轴**上：

1. **轴 1｜记录内逐搏形态异质性（Within-Record Morphological Heterogeneity, $\mathcal{H}_{\text{morph}}$）**
   - **数学定义**：每搏 SPD/相关矩阵相对记录内中心 $M_{\text{rec}}$ 的测地偏离分布（最大偏离、分位数尾部、双峰簇分离度、最大搏相对中位搏 SNR、偶极子逃逸能 $\eta_k$、以及偶-奇搏交替测地距 $\delta_R(P_{2k}^{\text{STT}}, P_{2k+1}^{\text{STT}})$）。
   - **物理本质**：捕捉**瞬时、阵发、逐搏跳变**的异位激动或复极不稳定；天然抗跨患者解剖基线差异。
   - **局限**：对**持续性、每搏一致异常**的疾病（如永久性 RBBB/LBBB、陈旧性 MI、LVH）几乎失明（因为记录内每搏都长一样，离散度很低）。
2. **轴 2｜前向对齐后的绝对流形位置与搏内 QRS–ST-T 测地耦合（Aligned Absolute Manifold Position & Spatial QRS-T Geodesic, $\mathcal{P}_{\text{abs}}$）**
   - **数学定义**：经 `SPDAlign` / `CorBN` 跨中心对齐后的记录级 Karcher 均值切坐标 $\mathrm{Log}_I(\hat{M}_{\text{QRS}}), \mathrm{Log}_I(\hat{M}_{\text{STT}})$、3D 主偶极子特征值偏心率 $(\lambda_1/\lambda_2, \lambda_2/\lambda_3)$、以及**内蕴空间 QRS–ST-T 测地距** $d_{\text{QT-geo}} = \delta_R(M_{\text{QRS}}, M_{\text{STT}})$（经典心脏电生理强预后指标 **Spatial QRS-T Angle** 在 SPD 流形上的严格高维推广，同时捕获空间夹角与形态展宽！）。
   - **物理本质**：捕捉**持续性传导阻滞、局灶心肌损伤/缺血、心室肥厚重塑**造成的全局电偶极子空间指向与去极化-复极化离散度畸变。
   - **黎曼护城河最强处**：跨医院/跨患者存在大尺度 $GL(d)$ 前向模型偏移，轴 2 正是 `SPDAlign` / `CorBN` 展现显著 `Riemannian >> Euclidean` 优势的核心阵地！
3. **轴 3｜相对节律与相空间动力学几何（Relative RR & Phase-Space Rhythm Geometry, $\mathcal{R}_{\text{rhythm}}$）**
   - **数学定义**：尺度不变的对数 RR 比值 $\ell_k = \log(\mathrm{RR}_k / \mathrm{RR}_{k-1})$、3 维延迟嵌入 Lorenz/Poincaré 轨迹的 $3\times 3$ SPD 协方差矩阵 $C_{\text{RR}} \in \mathcal{S}_{++}^3$（刻画节律点云的各向异性、长短轴比与多模态聚类）、以及**形态-节律同步耦合**（最大轴 1 异位搏是否伴随联律间期缩短与完全代偿间歇 $\mathrm{RR}_{k^*-1}+\mathrm{RR}_{k^*} \approx 2\overline{\mathrm{RR}}$）。
   - **物理本质**：把“室早（高轴 1 + 完全代偿）”与“房早（低轴 1 + 不完全代偿）”及“房颤（各向同性高熵 $C_{\text{RR}}$ + 低轴 1）”从机理上彻底劈开。

### 三轴黎曼心脏数字标志物 × 十大核心心电病种适配矩阵

| 疾病类别 | 代表病种 | 主导黎曼轴 | 核心几何物理信号 | 黎曼 > 欧氏预期护城河等级 | 现有/公开验证数据 |
|---|---|---|---|---|---|
| **1. 室性异位** | **PVC（单形/多形/成对/二联律）** | **轴 1（主）＋轴 3（辅）** | 单搏相对 $M_{\text{rec}}$ 剧烈测地跳变＋完全代偿间歇＋QRS-ST-T 反向复极 | **中（静息）/ 极高（动态漂移）** | **已有开发 T/V** + INCART + MIT-BIH |
| **2. 传导阻滞（持久）** | **RBBB / LBBB** | **轴 2（主）** | V1–V6 导联间特征性反相相关坐标（$\mathrm{Cor}^+(8)$ 强聚类）＋大 $d_{\text{QT-geo}}$ | **极高（跨中心 `SPDAlign`/`CorBN` 对齐）** | **已有开发 T/V（RBBB）** + PTB-XL（CD） |
| **3. 急性缺血与心梗** | **MI（前壁/下壁/侧壁）/ STEMI / NSTEMI / 短暂缺血** | **轴 2（主）＋流式轴 1（动态缺血）** | 局灶导联对 ST-T 相关子块剧烈偏移＋空间 QRS–ST-T 测地距 $d_{\text{QT-geo}}$ 暴涨；动态下 `StreamSPD` 剥离体位假 ST 移位 | **极高（`ltstdb` 体位抗干扰＋跨中心缺血定位）** | PTB-XL（MI/STTC）+ **`ltstdb`** |
| **4. 结构重塑与心肌病** | **LVH / HCM（肥厚型心肌病）** | **轴 2（主）** | 劳损型（strain）QRS-T 极端空间背离（大 $d_{\text{QT-geo}}$）＋偶极子特征谱偏心率重塑 | **高（增幅/胸壁厚度增益不变，相关流形天然剥离肥胖/电极阻抗干扰）** | PTB-XL（HYP） |
| **5. 猝死预警复极不稳定** | **微伏级 T 波电交替（TWA）** | **轴 1（主，偶-奇交替子轴）** | 连续偶搏与奇搏 ST-T 矩阵在流形上的周期-2 测地振荡 $\delta_R(P_{2k}^{\text{STT}}, P_{2k+1}^{\text{STT}})$ | **极高（微伏级高信噪比空间聚合，远胜单导联欧氏）** | PhysioNet TWA Challenge (`twadb`) |
| **6. 房性快速心律失常** | **AF / 阵发房颤（PAF）** | **轴 3（主）＋低轴 1（确认）** | 延迟嵌入 $C_{\text{RR}} \in \mathcal{S}_{++}^3$ 呈高熵各向同性球状（窦律呈细长雪茄状）＋低 QRS 轴 1 异质性 | **中（流式 PAF 起止切换高）** | **已有开发 T/V（AF）** + **`cpsc2021`** |
| **7. 房性异位与室内差传** | **PAC / Ashman 现象** | **轴 3（主）＋轴 1（分层）** | 提前搏＋不完全代偿间歇；普通 PAC 轴 1 极低，伴差传 PAC 轴 1 升高但无室早型反向复极 | **中-高（解耦 PVC/PAC 假阳性核心机制）** | **已有开发 T/V（PAC）** + MIT-BIH |
| **8. 恶性室速起始** | **NSVT / VT / VF** | **流式轴 1（主）＋轴 2 谱坍塌** | 连续多窗偏离个人正常流形基线 $M_t$ 且频谱/特征值结构剧烈重构 | **极高（运动/动态下超快 `<1s` 触发）** | MIT-BIH + CU Ventricular (`cudb`) |
| **9. 房室传导阻滞** | **II°/III° AVB / Wenckebach** | **轴 3（主）＋轴 2（逸搏定位）** | 对数 RR 空间离散多峰聚类；室性逸搏同步引发轴 1/轴 2 畸变 | **中** | PTB-XL（CD）+ MIT-BIH |
| **10. 电解质与通道病** | **高钾血症 / 长 QT / Brugada** | **轴 2（ST-T 坐标＋$d_{\text{QT-geo}}$）** | ST-T 导联相关格局系统性重排（如 V1–V2 穹隆抬高、全导联高尖 T 波相关增强） | **高（增益/放大器标定无关）** | MIMIC-IV-ECG / PTB-XL+ |

**核心战略洞察**：
1. **数学适配度排名前四的“黎曼黄金病种”**：① **急性/动态缺血与 MI**（`d_QT-geo` + 体位不变流式跟踪）；② **RBBB / LBBB 传导阻滞**（跨医院前向对齐 `SPDAlign/CorBN`）；③ **动态/可穿戴 PVC 与 NSVT**（增益＋体位不变流式异常检测）；④ **微伏级 T 波电交替（TWA）与 LVH/HCM 猝死风险分层**（高维空间复极离散度）。
2. **零新增数据即刻验证优势**：我们现有的冻结开发集 `T/V`（7,112 条）**已经天然覆盖全部三条轴**（`PVC`=轴 1+3，`RBBB`=轴 2，`AF`=轴 3，`PAC`=轴 3 对比轴 1）！无需等待外部采集，明天就能在冻结开发集上验证“三轴黎曼框架 vs 欧氏对照”的四病种宏平均跃升。

---

## 三、杀手级临床与产品落地场景：户外 / 可穿戴 / 动态心电监测深度评估（问题 3 深度解答）

当前可穿戴心电市场存在一个巨大的结构性断层：**消费级单导联手表（如 Apple Watch，参见 *JACC* 2026 EQUAL 试验）只能在静止时按压 30 秒查房颤，运动时全面失效且看不见室早、心肌缺血和传导阻滞；而医疗级多导联动态 Holter 贴片依赖高湿凝胶电极、受运动/出汗/体位漂移干扰严重、耗电大且高度依赖人工技师复核**（参见 *Nature Medicine* 2025 Johnson 等人工作）。

**多导联户外/运动/居家可穿戴 ECG（3–4 导联干电极胸带/医疗贴片、智能压缩背心、高海拔登山/耐力运动/野外急救/14 天居家 Holter）恰恰是黎曼流形几何最具物理说服力、最难被纯波形深度学习替代的杀手级产品场景！**

### 1. 黎曼几何在户外可穿戴设备上的三大硬核物理与工程护城河

| 户外/可穿戴真实物理痛点 | 传统欧氏波形 / 1D-CNN 的崩溃机理 | 黎曼流形几何的精确数学护城河 | 可量化工程收益 |
|---|---|---|---|
| **护城河 1：出汗、干电极接触压力波动、皮肤角质干燥 → 逐导联接触阻抗 $Z_i(t)$ 时变漂移** | 皮肤-电极阻抗随出汗与运动剧烈波动，导致各通道幅值按未知时变正系数 $d_i(t)$ 独立缩放，传统振幅阈值、欧氏模板与未归一化 CNN 特征发生严重漂移与校准崩溃 | **全秩相关流形 $\mathrm{Cor}^+(d)$ 与 LSM / CorBN 对任意逐导联正增益对角矩阵 $D(t) \in \mathrm{Diag}_+(d)$ 严格零误差不变**：$R(D(t)X) \equiv R(X)$（本团队代码已双精度实测最大漂移 `< 1.4e-14`） | 消除出汗/干电极压紧变化引起的幅值误报，支持 7–14 天免凝胶干电极连续佩戴 |
| **护城河 2：衣物移位、背负背包、体位切换（站立/奔跑/仰卧/侧卧/攀爬）→ 胸廓电偶极子前向矩阵旋转与剪切 $W(t)$** | 体位从站立变为左侧卧或背心移位 2 cm，心脏相对电极的三维电轴旋转 $20^\circ\text{–}40^\circ$，引发剧烈波形极性反转与“假性 ST 段压低”（临床 Holter 缺血误报头号元凶） | **AIRM 测地距对任意非奇异线性混合 $W(t) \in GL(d)$ 严格同余不变**：$\delta_R(W C_1 W^\top, W C_2 W^\top) \equiv \delta_R(C_1, C_2)$；叠加流式慢跟踪基线 $M_t$，平滑吸收体位慢变而不产生任何假性异常跳变 | 攻克户外运动与夜间翻身的体位假报警，使“可穿戴连续缺血＋室早监测”真正可用 |
| **护城河 3：野外/高海拔/长程监测的极致电池与带宽约束（无网/弱网/微型电池）** | 24h 持续蓝牙/卫星回传多导联 250 Hz 原始波形或端侧持续跑大型 CNN，电池数小时耗尽，卫星回传带宽不可承受 | **Tier-1 `StreamSPD` 极轻闭式流形守卫**：$3\times 3 / 4\times 4$ 矩阵在线测地距仅需 **`~1–2k FLOPs`**（Cortex-M4F 耗时 **`< 0.2 ms`**、均功耗 **`< 1–5 mW`**、RAM `< 16 KB`），**仅在确认流形事件窗时唤醒 BLE/云端 Tier-2 深度模型（`ECGFounder / BiGRU-MT4`）** | 无线传输与深度学习推理功耗直降 **`90–98%`**，电池续航提升 `10×–30×`，弱网/高海拔可本地离线缓存数百小时关键异常片段 |

### 2. 必须正视的四大真实工程风险与硬性物理边界（绝不夸大）

1. **硬边界 1：最低导联数门槛（$d \ge 3$ 独立导联）——不适用于单导联手表！**
   - 1 导联手表（Apple Watch / Garmin）只有 $1\times 1$ 标量方差，**根本不存在多导联空间 SPD 流形**；2 导联（如普通双导联 Holter）仅有 1 个相关自由度，虽可通过时间延迟增广为 $4\times 4$ 相空间协方差，但不再满足纯空间 $GL(d)$ 旋转不变性。
   - **产品定位铁律**：本技术的精准形态是 **3 导联正交/准正交胸贴或运动胸带**（4 电极构成 3 路近似 Frank $X, Y, Z$ 正交向量，恰好对应心脏 3D 电偶极子物理维度！）或 **4–6 导联智能压缩背心/运动内衣**，明确错位竞争、绝不硬凑单导联手表。
2. **硬风险 2：剧烈运动伪影与电极脱落（非线性加性噪声，不在 $GL(d)$ 群内！）**
   - 冲刺跑、高海拔寒战、电极瞬时悬空脱落产生的是**强加性冲击、放大器饱和削波或单通道断路**，既不满足 $D(t)$ 乘性缩放也不满足 $W(t)$ 线性混合，且会导致 R 峰检测器（`detect_r`）彻底失效。
   - **强制工程对策**：① Tier-1 彻底改为**无 R 峰滑动窗 `StreamSPD`**；② 引入 **`Geo-SQI` 几何质量门控**（监测矩阵条件数 $\kappa(C_t)$、行列式上下界削波/断路判定、带外高频肌电比，必要时融合低功耗 3 轴 IMU 加速度计运动门控）；③ 质量门控未过时强制 $\eta_t = 0$，**冻结流形基线 $M_t$ 更新**，阻断伪影毒化。
3. **硬风险 3：极限运动高心率引起的生理形态连续重塑**
   - 越野跑或高海拔冲顶心率达 160–185 bpm 时，QRS 略变窄、QT 显著缩短、P 波与 T 波融合，正常窦速的 SPD 位置会随心率连续漂移。必须设置**心率自适应时间常数或双时间尺度基线**，并在高心率运动队列上严格考核“窦速不误报室早/缺血”。
4. **硬风险 4：24 小时 10 万搏下的“报警疲劳”难题**
   - 每天约 `100,000` 次心搏中，哪怕 `0.1%` 的逐搏假阳性就是每天 100 次误报，临床与户外场景完全不可接受。因此 **Tier-1 绝不直接向用户报警**，而是定位为高敏感度（`≥ 97%` 事件召回）的**无监督事件切片触发器**，所有告警必须经过 **Tier-2 片段级校准深度模型＋节律一致性复核**，把每日可操作误报死死压在 `< 1–2 次/天`。

### 3. 可落地的两阶段「户外可穿戴＋多病种黎曼」科研与产品路线图

#### 阶段 1（第 1–2 个月｜零硬件采购，纯公开权威数据＋LJ 算力，锁定顶刊级科学铁证）
- **子线 1A｜现有冻结开发集＋PTB-XL 多病种三轴验证与 3 导联可穿戴仿真**
  - 在现有冻结 7,112 条 `T/V`（`[PVC, PAC, AF, RBBB]`）与 `PTB-XL`（`[NORM, MI, STTC, CD, HYP]`）上，并行对比 **12 导联全量** 与 **3 导联可穿戴子集**（如 `[I, II, V2]` 及 Kors 逆变换准正交 3 导联），叠加真实 `nstdb` 电极运动/肌电噪声＋时变干电极阻抗漂移（0.3×–3.0×）＋随机 $SO(3)/GL(3)$ 体位旋转，跑通 `ECGFounder/xECG` + `SPDAlign/CorBN` 3 轴框架。
  - **交付物**：一张击穿审稿人全部质疑的核心对比图——在干净静息 12 导联上已达顶尖精度（AP `0.84–0.87+`），而在**跨中心多病种＋3 导联可穿戴阻抗/体位/噪声压力下，黎曼流形以压倒性统计显著优势（`+5 ~ +15 pp, p < 0.001`）全面碾压同构欧氏与纯波形基线**！
- **子线 1B｜五大公开长程动态/可穿戴金标准数据库流式验证（`StreamSPD`）**
  - **INCART (`incartdb`, 30 min, 3 导联子集)**：长程连续 PVC 触发灵敏度与流式延迟；
  - **MIT-BIH (`mitdb`) + Noise Stress Test (`nstdb`, SNR 24→0 dB)**：真实电极运动 `em` / 肌电 `ma` / 基线漂移 `bw` 下的抗噪极限；
  - **Long-Term ST Database (`ltstdb`, 21–24 h)**：真实急性缺血 ST 改变 vs 体位假性 ST 偏移分离（核心杀手锏实验！）；
  - **CPSC 2021 (`cpsc2021`)**：动态阵发房颤起止段检测；
  - **BUT QDB (`butqdb`, 含 3 轴 ACC)**：验证 `Geo-SQI` 质量门控与运动伪影剔除准确率。

#### 阶段 2（第 3–6 个月｜低成本硬件原型＋真实户外/体位实测，冲刺旗舰论文＋专利转化）
- **端侧硬件原型（BOM `< $50`）**：基于现成开源模拟前端（TI `ADS1293` 或 ADI `MAX30003` 三通道）＋ `Nordic nRF52840 / STM32L4`（ARM Cortex-M4F）＋ 织物干电极 3 导联胸带/智能背心，用纯 C / CMSIS-DSP 实现 `StreamSPD`（3×3 闭式特征分解＋在线测地 EMA＋`Geo-SQI`），实测单窗耗时（目标 `< 0.5 ms`）、RAM（`< 16 KB`）、BLE 唤醒占比（`< 5–10%`）与整机连续续航。
- **结构化户外＋体位对照实测（小样本 IRB 伦理预实验，10–20 名健康与高风险受试者，同步佩戴 3 导联干电极胸带＋临床湿凝胶 Holter 金标准）**：
  - 覆盖 6 阶段真实工况：仰卧 → 左侧卧 → 右侧卧 → 站立 → 坡道快走/爬楼 → 30 分钟跑步出汗全过程；
  - 实测验证：① 体位翻转与出汗前后黎曼基线跟踪误差 vs 欧氏模板漂移；② 端-云双层能耗降低实测曲线；③ 形成 **顶刊论文（*Nature Medicine / npj Digital Medicine / IEEE TBME*）＋核心算法发明专利（双时间尺度流式 SPD 异常触发器）** 的双产出闭环。

---

## 四、给 CEO 与 Sir 的行动排序建议（严守 `E` 与 `Georgia` 封存铁律）

在**完全不解封内部锁定测试集 `E` 与 `Georgia`** 的前提下，建议按以下极低成本、极高信息量的“双快验门控”推进，约 **4–5 个 LJ GPU 小时**即可为 Sir 提供最终战略拍板所需全部硬数据：

1. **快验 A（方向 1 核心验证，`~2 GPU 小时`）**：接入零数据重叠的 **ECGFounder（*NEJM AI* 2025）** 与 **xECG（*npj Digital Medicine* 2026）**，在冻结开发 `T/V` 6 种子上跑 `FM-only` vs `FM + sham` vs `FM + riem40_s20/lsm` + 嵌套验证集 `F1@τ*_V` 校准。
   - **决策价值**：一眼看清我们能否把开发最优从 `0.8008 AP / 0.7273 F1` 直接拉爆至 **`0.84–0.87+ AP / 0.80+ F1`**，并证明黎曼几何在千万级基础模型上仍具独立护城河。
2. **快验 B（方向 2 + 方向 3 核心护城河验证，`~2–3 GPU 小时`）**：
   - 在现有冻结开发 `T/V` 四病种 `[PVC, PAC, AF, RBBB]` 上首次跑通 **3 轴黎曼指纹＋`SPDAlign`/`CorBN`**（含 3 导联可穿戴子集与阻抗/体位扰动压力测试）；
   - 同步在 **INCART（3 导联）＋ MIT-BIH/NSTDB（真实电极运动噪声）** 上跑通 **无 R 峰 `StreamSPD` vs 流式欧氏** 的单日 CPU 基准。
   - **决策价值**：用 `p < 0.001` 的铁证彻底解决“黎曼 vs 欧氏差距太小”的心腹大患，并实证户外可穿戴 3 导联流式路线的真实威力。
3. **最终战略分岔（由 Sir 在快验 A + B 汇总后拍板）**：
   - 若快验 A 与 B 均强通过：直接锁定升级后的旗舰范式（**千万级基础模型＋三轴多病种黎曼对齐＋户外可穿戴流式守卫**），按高标准完成锁定测试集 `E` 独立复核与确认，冲刺 *Nature Medicine / npj Digital Medicine* 级成果与可穿戴端侧转化；
   - 若仅快验 A 过线而快验 B 受限：以 `FM-Riem-Cal` 锁定当前医院多中心论文迅速推进 `E` 确认收官。

---

## 附：本备忘录全部经核验的 2025–2026 顶刊顶会文献与公开数据库索引

1. **ECGFounder**: Jun Li, Shenda Hong et al., *An Electrocardiogram Foundation Model Built on over 10 Million Recordings with External Evaluation across Multiple Domains*, ***NEJM AI***, Vol. 2, No. 7 (July 2025). DOI: [10.1056/AIoa2401033](https://doi.org/10.1056/AIoa2401033) · Code: [PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder).
2. **BenchECG & xECG**: Riccardo Lunelli, Angus Nicolson, Samuel Martin Pröll, Sebastian Johannes Reinstadler, Axel Bauer, Clemens Dlaska, *BenchECG and xECG: a benchmark and baseline for ECG foundation models*, ***npj Digital Medicine*** (2026). DOI: [10.1038/s41746-026-03196-y](https://doi.org/10.1038/s41746-026-03196-y) · Preprint: [arXiv:2509.10151](https://arxiv.org/abs/2509.10151) · Code: [dlaskalab/bench-xecg](https://github.com/dlaskalab/bench-xecg).
3. **ECG-FM**: Kaden McKeen, Sameer Masood, Augustin Toma, Barry Rubin, Bo Wang, *ECG-FM: an open electrocardiogram foundation model*, ***JAMIA Open***, Vol. 8, Issue 5 (Oct 2025), ooaf122. DOI: [10.1093/jamiaopen/ooaf122](https://doi.org/10.1093/jamiaopen/ooaf122) · Preprint: [arXiv:2408.05178](https://arxiv.org/abs/2408.05178).
4. **HuBERT-ECG**: Edoardo Coppola et al., *HuBERT-ECG as a self-supervised foundation model for broad and scalable cardiac applications*, medRxiv (2024–2026). Code/Weights: [Edoar-do/HuBERT-ECG](https://github.com/Edoar-do/HuBERT-ECG).
5. **K-MERL**: *Knowledge-enhanced Multimodal ECG Representation Learning with Arbitrary-Lead Inputs*, **EMNLP 2025 Findings**, [arXiv:2502.17900](https://arxiv.org/abs/2502.17900).
6. **Direct-to-Physician Ambulatory ECG AI**: Linda S. Johnson et al., *Artificial intelligence for direct-to-physician reporting of ambulatory electrocardiography*, ***Nature Medicine*** (2025). DOI: [10.1038/s41591-025-03516-x](https://doi.org/10.1038/s41591-025-03516-x).
7. **EQUAL Wearable AF RCT**: Nicole van Steijn, I. Blommestijn, S. Blok et al., *Enhanced Detection and Prompt Diagnosis of Atrial Fibrillation Using Apple Watch: A Randomized Controlled Trial (EQUAL Trial)*, ***JACC*** (Jan 2026). DOI: [10.1016/j.jacc.2025.11.032](https://doi.org/10.1016/j.jacc.2025.11.032).
8. **BeatRhythm-TTA**: Wenhan Jiang, Zhipeng Deng, Jiale Zhou, Haolin Wang, Yafei Ou, Yefeng Zheng, *Test-Time Adaptation for ECG Classification via SQI-Gated Self-Training and Beat-Rhythm Consistency*, **MICCAI 2026**, [arXiv:2608.23347](https://arxiv.org/abs/2608.23347) · Code: [Vincent-Wenhan/BeatRhythm-TTA](https://github.com/Vincent-Wenhan/BeatRhythm-TTA).
9. **CorBN**: Jiarui Yang, Chen Hu, Tianyang Xu, Cong Hu, Tao Zhou, Xiao-Jun Wu, Rui Wang, *Riemannian Batch Normalization on Correlation Manifolds for EEG Decoding*, **MICCAI 2026**, LNCS Vol. 16894, pp. 491–501 · Code: [JiaruiYang-AI/CorBN](https://github.com/JiaruiYang-AI/CorBN).
10. **SPDAlign**: Shanglin Li, Shiwen Chu, Okan Koç, Chenyu Liu, Qibin Zhao, Motoaki Kawanabe, Mitsuo Kawato, Yi Ding, *SPDAlign: Interpretable Riemannian Alignment for EEG Forward Modeling Shifts*, arXiv (Oct 2026), [arXiv:2610.06315](https://arxiv.org/abs/2610.06315).
11. **CorNets (PHCM / LSM / OLM)**: Ziheng Chen, Xiaojun Wu, Bernhard Schölkopf, Nicu Sebe, *Riemannian Networks over Full-Rank Correlation Matrices*, **ICML 2026** (PMLR v306), [arXiv:2605.19073](https://arxiv.org/abs/2605.19073).
12. **Online Riemannian Hypergraph TTA**: *Multi-Feature Riemannian Hypergraph for Online Test-Time Adaptation of Motor Imagery Brain-Computer Interface*, arXiv (Aug 2026), [arXiv:2608.16134](https://arxiv.org/abs/2608.16134).
13. **Covariance Pooling Riemannian Theory**: *Understanding Matrix Function Normalizations in Covariance Pooling through the Lens of Riemannian Geometry*, **ICLR 2025**.
14. **公开标准数据集 DOI**：`PTB-XL` (`10.13026/kfzx-aw45`) · `PTB-XL+` (`10.13026/g6h6-7g88`) · `INCART` (`10.13026/C2V88N`) · `MIT-BIH Arrhythmia` (`10.13026/C2F305`) · `MIT-BIH Noise Stress Test (nstdb)` (`10.13026/C2HS3T`) · `Long-Term ST Database (ltstdb)` (`10.13026/C2G01T`) · `CPSC 2021` (`10.13026/h37m-r024`) · `BUT QDB` (`10.13026/kah4-0w24`).
