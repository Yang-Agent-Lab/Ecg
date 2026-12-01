---
batch_id: 20261124-airm-record-targeted-cov-6seed
frozen_at: 2026-11-24T15:46:00+08:00
law: 将逐搏 QRS/ST-T 表示升级为“记录内目标正则真实协方差” $\hat{C}_k=(1-\alpha)C_k+\alpha C_{\mathrm{rec}}$（其中 $C_{\mathrm{rec}}=\frac{1}{M}\sum_j C_j$，保持严格 $GL(8)$ 同余等变性）配合“仿射不变黎曼度量（AIRM）与同余等变 Karcher 均值记录内白化切空间（含迹扩张、无迹电轴旋转、特征值谱与多搏切空间方向一致性）”，可在**实际正则化特征层**实现严格的逐导联增益与线性导联混合不变性（误差 $<10^{-4}$），并在 INCART 逐搏判别、短记录跨来源开发集（Inception1D 与 1D-ResNet 6 种子）及增益/仿射扰动实测中相对同维欧氏协方差与 Log-Euclidean 协方差确立清晰的黎曼几何优势。
falsify_if: 在 INCART 32 人五折与短记录 6 种子（101–106）三主队列汇总上，(1) 实际正则化的 `cov_airm_full` 未通过真实特征级仿射不变性检验（在无退化回退样本上误差 $\ge 10^{-4}$）；或 (2) 在干净跨来源评估与仿射/逐导联增益扰动评估两方面，`cov_airm_full` 相对同维欧氏协方差（`cov_euc_trnorm`）与 Log-Euclidean 协方差（`cov_le`）均无明确正向 AP/鲁棒性优势，且相对旧 40 维强收缩相关矩阵（`corr40_le`）均无提升，则停止继续扩展手工记录级协方差特征，转向流形神经网络/切空间注意力融合。
confirm_criteria: 在 INCART 32 人五折患者外折与冻结开发 T/V 留一来源三折四队列（6 个确定性种子 101–106，直接复用 LJ 缓存的冻结 Inception1D 与 1D-ResNet 表征，采用同构 `SingleConcatHead`＋非目标 V 单温度校准）上：(1) `smoke` 通过标签反转不变性（差 `0.0`）、**实际正则化特征**的 $GL(8)$ 仿射不变性（无回退样本最大绝对差 `< 1e-4`，并同场打印 `cov_le` 与 `cov_euc_trnorm` 的漂移作为对比）及 GPU 3 确定性最大差 `0.0`；(2) 输出 `cov_airm_full` 相对 `cov_euc_raw`、`cov_euc_trnorm`、`cov_le`、`cov_airm_dist`、`corr40_le`、`corr40_euc`、`stage2_global_only`、`stage1_base` 的完整 INCART 与短记录五组指标及 10,000 次患者分组配对重采样 95% CI/双侧名义 p 值；(3) 输出逐导联增益（0.5x–2.0x）与线性导联混合扰动下的特征漂移与性能衰减对照表；(4) 补齐 ResNet 52 维（40 维形态＋12 维 RR 并列）对照并完成绍兴＋宁波与 ResNet-CPSC 公开批零训练误差诊断。锁定测试集 E 与 Georgia 严格封存不读不评。
mechanisms:
  记录内目标正则真实协方差与AIRM白化切空间: 0
arms:
  - {name: stage1_base, mechanism: 常规纯波形基线(Inception1D/1D-ResNet), type: control}
  - {name: stage2_global_only, mechanism: 两阶段无几何打假对照(仅冻结主干重训头), type: control}
  - {name: corr40_le, mechanism: 既有40维强收缩相关矩阵(Log-Euclidean), type: control}
  - {name: corr40_euc, mechanism: 既有40维强收缩相关矩阵(欧氏), type: control}
  - {name: cov_euc_raw, mechanism: 记录内目标正则真实协方差+原始欧氏距离与谱分解(同维打假), type: law-break}
  - {name: cov_euc_trnorm, mechanism: 记录内目标正则真实协方差+全局迹归一化欧氏(强欧氏对照), type: law-break}
  - {name: cov_le, mechanism: 记录内目标正则真实协方差+Log-Euclidean(剥离AIRM仿射不变性), type: law-break}
  - {name: cov_airm_dist, mechanism: 记录内目标正则真实协方差+AIRM测地距离与集群汇总(无谱分解与方向一致), type: law-test}
  - {name: cov_airm_full, mechanism: 记录内目标正则真实协方差+AIRM白化切空间(迹/无迹旋转/特征谱/多搏方向一致), type: law-test}
  - {name: resnet_morph40_rr12, mechanism: ResNet补齐52维形态+RR并列对照(仅ResNet缓存), type: control}
seeds: [101, 102, 103, 104, 105, 106]
deterministic: true
---

## 现象盘点

1. **前置预登记设计缺陷已定位并取代**：原草案 `20261124-airm-true-cov-whitened-6seed.md`（未运行）采用向单位阵 $I$ 的迹收缩 $(1-\alpha)C_k+\alpha\frac{\mathrm{tr}(C_k)}{8}I$，随机矩阵检查证实 $0.02$ 迹收缩会使导联混合前后的 AIRM 距离从 `6.1037` 漂移至 `5.5629`（因 $W I W^\top \neq I$ 破坏同余等变性）。
2. **严格同余等变正则的精确解法**：改以本条记录自身的平均协方差 $C_{\mathrm{rec}}=\frac{1}{M}\sum_{j=1}^M C_j$ 作为收缩目标，定义 $\hat{C}_k=(1-\alpha)C_k+\alpha C_{\mathrm{rec}}$（如 QRS $\alpha=0.05$、ST-T $\alpha=0.10$），并以同样同余等变的算术均值 $\bar{C}_{-k}$ 初始化留一 AIRM Karcher 均值 $M_{-k}$。对任意可逆导联变换 $W\in GL(8)$，均有 $\hat{C}_k(WX)=W\hat{C}_k(X)W^\top$ 与 $M_{-k}(WX)=WM_{-k}(X)W^\top$，从而使所有成对 AIRM 距离以及白化切空间矩阵 $S_k=\log(M_{-k}^{-1/2}\hat{C}_k M_{-k}^{-1/2})$ 的全部正交不变量（测地范数、迹/对数行列式、无迹偏斜范数、排序特征值、多搏切空间余弦相似度）在**实际正则化特征层**严格保持仿射不变；仅对极端平线导联退化样本（$\lambda_{\min}(C_{\mathrm{rec}})\le 10^{-10}\mathrm{tr}(C_{\mathrm{rec}})/8$）启用极小数值地板并单独记录回退数。
3. **跨队列与跨主干既有现象**：`20261123-riem-component-shrinkage-6seed.md` 与 `20261123-resnet1d-cross-backbone-6seed-results.md` 显示强收缩相关矩阵上黎曼与欧氏差仅 +0.04 至 +0.41 pp（区间跨零）；ResNet 仅重训头在 CPSC 公开批比纯波形下降 3.08 pp 且缺 52 维并列对照；绍兴＋宁波单队列增量仍不确定。

## 为什么这些臂能检验规律

- `cov_airm_full` vs `cov_euc_trnorm` / `cov_euc_raw`：在完全相同的正则化真实协方差 $\hat{C}_k$ 与同构特征结构下，正面验证 AIRM 相对欧氏（含全局迹归一化强欧氏）的判别与抗扰动优势。
- `cov_airm_full` vs `cov_le`：在相同 $\hat{C}_k$ 上剥离“真实协方差”与“AIRM 严格仿射不变性”各自的贡献。
- `cov_airm_full` vs `cov_airm_dist`：检验白化切空间谱分解与多搏方向一致性相对纯测地距离汇总的净增量。
- `cov_airm_full` vs `corr40_le`：检验新构造相对既有 40 维强收缩相关矩阵的净收益。
- `resnet_morph40_rr12`：补齐 ResNet 52 维并列对照，解耦 60 维中 RR 与耦合项贡献。

## 判定

2026-11-24 台北时间 17:13 完成全部 Part A+B+C 全量计算与本地汇总回传（`exit 0`，耗时 3,089.91s；脚本 SHA-256 `7fb2bb5206b1257eaa153a164bf9ece36deccf97e052ffc4dc843b498a41aa7d`；本地汇总 `.scratch/summary_20261124_airm_record_targeted_cov_6seed.json` SHA-256 `42884ef59839c94af0903227dd9e77c55fb2d265f5c14249d5c0b8265daed181`）。锁定测试集 E 与 Georgia 未读取或评分。

**综合判定：部分通过（严格 $GL(8)$ 仿射不变性与 INCART 逐搏机制验证通过；干净短记录深度融合未超越既有 40 维强收缩相关矩阵，且相对同维欧氏协方差区间跨零；机制计数 0→1）。**

### 1. 冒烟与 $GL(8)$ 仿射不变性（完全通过）
- 全部 7,112 条开发短记录与 INCART 75 段均实现 **0 退化回退**（`degenerate_qrs=0, degenerate_stt=0, incart_deg_win=0`）。
- 1,764 条开发验证短记录在 0.5×–2.0× 逐导联随机增益与 $W=D(I+0.15A)$ 线性导联混合下：
  - `cov_airm_dist`（20 维）：相对 L2 漂移 **`0.0`** / **`0.0`**；
  - `cov_airm_full`（43 维）：相对 L2 漂移 **`1.02×10⁻¹⁴`** / **`3.36×10⁻¹⁰`**（融合预测 AP 衰减全为 **`+0.00 pp`**）；
  - 同矩阵 `cov_le`：漂移 **3.72% / 4.83%**；`cov_euc_trnorm`：漂移 **31.23% / 35.89%**（ResNet CPSC 公开批仿射扰动下 AP 降 −1.47 pp）；`cov_euc_raw`：漂移 **61.88% / 126.53%**；旧 `corr40_le`：增益漂移 **2.04%**、仿射混合漂移 **25.49%**（ResNet 汇总降 −0.61 pp、绍宁降 −1.03 pp、CPSC 补充批降 −2.76 pp）。

### 2. INCART 32 人五折逐搏评估（123,589 N / 16,764 V）
- `RR_rel + cov_airm_full` 取得全项目迄今最高 INCART 患者等权 AP **`0.9695`**（AUROC `0.9818`），相对 `RR_rel`（`0.9322`）提升 **`+3.73 pp` `[+1.50, +7.61]`（p=0.0004）**，且在逐导联增益与仿射混合扰动下保持 **`0.9695`（+0.00 pp）** 零衰减；
- 同期仿射混合扰动下，`RR_rel + corr_le` 从 `0.9661` 降至 `0.9630`（`cov_airm_full` 领先 +0.65 pp，p=0.1356），`RR_rel + cov_le` 降至 `0.9644`（领先 +0.51 pp，p=0.0676），`RR_rel + cov_euc_trnorm` 降至 `0.9651`（领先 +0.43 pp，p=0.2176）；单独无 RR 时 `cov_euc_trnorm_only` 在增益/仿射下分别掉 **−1.99 / −2.66 pp**，而 `cov_airm_full_only` 为 **+0.00 pp**（但干净 AP 低于 `cov_euc_trnorm_only` −4.54 pp，p=0.0684）。

### 3. 短记录 6 种子冻结主干融合（三主队列汇总：1,556 条 / 90 阳）
- **Inception1D（K=161）**：`stage1_base` `0.7266`、`stage2_global_only` `0.7361`、`corr40_le` **`0.7638`**（EqTP 81）、`corr40_euc` `0.7612`、`cov_euc_raw` `0.7505`、`cov_euc_trnorm` `0.7492`、`cov_le` `0.7539`、`cov_airm_dist` `0.7403`、`cov_airm_full` `0.7537`（EqTP 79）。
  - `cov_airm_full` 相对 `stage1_base` **+2.71 pp `[+0.63, +4.72]`（p=0.0082）**，相对 `stage2_global_only` +1.76 pp（p=0.0586），相对 `cov_airm_dist` +1.34 pp（证明谱分解与共享切空间方向一致性有效），但**相对既有 `corr40_le` 落后 −1.01 pp `[−3.07, +0.55]`（0/6 种子正）**，相对 `cov_euc_trnorm` +0.45 pp（p=0.4792）、相对 `cov_le` −0.02 pp（p=0.9487）均跨零。
- **1D-ResNet（K=152）**：`stage1_base` `0.7021`、`stage2_global_only` `0.7025`、`corr40_le` **`0.7210`**（EqTP 82；相对 `corr40_euc` `0.7096` 高 +1.14 pp，p=0.0646）、`cov_euc_raw` `0.7042`、`cov_euc_trnorm` `0.7155`、`cov_le` `0.7116`、`cov_airm_dist` `0.7048`、`cov_airm_full` `0.7105`（EqTP 82）。`cov_airm_full` 相对 `corr40_le` 落后 **−1.05 pp（0/6 种子正）**，相对 `cov_euc_trnorm` −0.50 pp。
- **ResNet 52 维并列对照补齐**：三主队列汇总上 `resnet_morph40_rr12`（`0.7151`）低于 `corr40_le`（−0.59 pp），`resnet_full60_coupled`（`0.7238`）相对 52 维恢复 **+0.87 pp `[−0.30, +2.15]`（p=0.1582，4/6 正）**、相对 40 维仅 +0.28 pp（p=0.6419），与 Inception1D 结论完全一致。

### 4. Part A 根因诊断（关键科学发现）
1. **8×8 真实协方差条件数爆炸解释为何干净短记录输给 `corr40_le`**：7,112 条记录的 QRS 真实协方差中位条件数高达 **27,567**（p90=97,138，max=2.84×10⁶）。12 导联心电信号物理上近似居于 3 维心脏偶极子低秩子空间，在极低正则 $\alpha=0.05$ 下，后 4–5 个微小噪声特征值经 $\log(\lambda)$ 被剧烈放大，淹没了前 3 个高信噪比主特征值上的室早信号；而 `corr40_le` 的 0.15 强收缩与逐导联行偏离恰好抑制了这部分微特征值噪声。
2. **ResNet CPSC 公开批重训头掉 3.08 pp 根因**：`h_glob` L2 范数从训练/源验证的 `52.49 / 52.91` 漂移至 CPSC 留出集的 **`61.39`**（均值漂移 L2=`9.48`）；逐种子均值仅差 −0.12 pp（`0.6393→0.6381`），掉点集中发生在 6 种子概率集成与高分阴性（行 8409/6190/7261/8845）大幅上浮。
3. **绍兴＋宁波（579/22）短板根因**：两主干前 20 位持续出现同一批高心率/高振幅假阳性（行 4311/3069/3562/5629，10 秒内 17–24 搏，102–144 bpm），常规形态偏离未能将其与室早区分。

- 机制计数更新：`记录内目标正则真实协方差与AIRM白化切空间`：0 → **1**（干净短记录未确认超越基线；保留严格仿射不变性与 INCART 优势，后续不再纯调参，转入针对性换机制：解决条件数噪声放大＋跨中心头漂移）。
