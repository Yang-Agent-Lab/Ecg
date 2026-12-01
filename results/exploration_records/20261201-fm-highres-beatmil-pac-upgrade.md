---
batch_id: 20261201-fm-highres-beatmil-pac-upgrade
frozen_at: 2026-12-01T03:25:00+08:00
law: 千万级基础模型 ECGFounder 在跨医院 10 秒心电上房早（PAC）仅 0.4315（冻结 0.4167）、室早（PVC）仅 0.7520，根因是末层全局平均池化（T=20，每步 512 ms）抹平了偶发单搏，且缺乏逐搏间期时序对齐；从其高 4 倍时间分辨率的冻结中高层特征图（stage 4，C=400，T=79，128 ms/步）按 R 峰抽取逐搏表征，显式对齐同搏相对 RR 间期送入轻量化心搏序列双向 GRU ＋ 病种专属门控多实例注意力（FM-BeatMIL），并与全段表征兜底分支及解耦黎曼局部引擎协同，可大幅突破房早短板（目标 PAC AP >= 0.48+、F1@τ*_V 同步显著回升）并把统一四病种宏 AP 推破 0.750+，同时显著击败均值池化、同记录 RR 错位与等覆盖偏移窗三路反证。
falsify_if: 在 seed 101 三折留一来源开发集主三队列（pooled_3main，1,556 条 / 1,484 组）上，若不满足下方 confirm_criteria 中的任一条晋级条件（即 fm_beatmil_aligned 房早 AP < 0.475，或未同时超越 meanpool / rr_shuffled / offset_win 三路反证，或接入批 H 后统一四病种宏 AP < 0.7460，或室早 < 0.802，或房颤 < 0.952），则 Stage 1 结束后立即止损、不扩 6 种子（机制计数 0 -> 1）。
confirm_criteria: 阶段 1 单种子筛选（seed 101 × 3 留一来源折，pooled_3main 1,556 条 / 1,484 组）全部同时满足（AND）以下条件方可自动晋级阶段 2 扩 6 种子（102-106）：(1) 正式前 Smoke 通过 R 峰与 stage 4（C=400, T=79）时间步零越界、边界零填充局部 3 步窗校验、偏移窗唯一中心时间步覆盖一致（0 差异，并如实报告实测的边界零填充 3 步窗覆盖差分布）、全段 h_global 复现误差 < 1e-5、零 NaN/Inf 及双次训练重放误差 == 0.0；(2) fm_beatmil_aligned 房早 AP >= 0.475，且严格高于三路反证（fm_beatmil_meanpool、fm_beatmil_rr_shuffled、fm_beatmil_offset_win）；(3) 经严格零泄漏非目标 V 学权解耦接入批 H 双引擎后，统一四病种宏 AP >= 0.7460，且室早 AP >= 0.802、房颤 AP >= 0.952。阶段 2 补齐 seeds 102-106 后以 10,000 次患者组配对 Bootstrap 最终判定。
mechanisms: {ECGFounder高分辨率中高层逐搏序列BeatMIL与解耦黎曼融合: 0}
arms:
  - {name: fm_global_ft_ref, mechanism: 历史ECGFounder微调与批G静态搏窗参照, type: control}
  - {name: fm_beatmil_meanpool, mechanism: 去门控多实例改均值池化反证, type: law-break}
  - {name: fm_beatmil_rr_shuffled, mechanism: 同架构同记录RR循环错位反证, type: law-break}
  - {name: fm_beatmil_offset_win, mechanism: 同架构等覆盖半RR偏移窗反证, type: law-break}
  - {name: fm_beatmil_aligned, mechanism: ECGFounder高分辨率中高层逐搏序列BeatMIL与解耦黎曼融合, type: law-test}
  - {name: fm_beatmil_plus_decoupled_riem, mechanism: 保持波形纯净的二阶段解耦黎曼与双引擎融合, type: law-test}
seeds: [101]
promotion_seeds: [102, 103, 104, 105, 106]
deterministic: true
---

# 批次预登记｜千万级基础模型高分辨率中高层心搏序列多实例网络（FM-BeatMIL）攻克房早短板

- **批次 ID**：`20261201-fm-highres-beatmil-pac-upgrade`
- **创建时间**：2026-12-01 03:25 +08:00
- **授权来源**：Sir 2026-12-01 03:20 明确批准同步攻关房早短板（45.1% AP / 48.5% F1）与四病种上限突破。
- **LJ 唯一写入目录**：`<SERVER_DATA_ROOT>/08_fm_beatmil_pac_upgrade/`（严禁修改 `01–07` 任何目录及迁移目录外任何文件）。
- **本机同步目录**：`<REPO_ROOT>/.scratch/20261201-fm-highres-beatmil-pac-upgrade/`
- **算力分配**：LJ **GPU 2**（`CUDA_VISIBLE_DEVICES=2`）＋ CPU 最多 8 核（与 GPU 1 上另一并行批严格隔离）。
- **绝对红线与授权开发加载入口**：仅限 7,112 条开发集 T/V（验证评估 1,764 条 / 主三队列 1,556 条），使用已核验零重叠官方 MGH/HEEDB `ECGFounder` 权重；**明确授权使用全项目既定开发入口 `mt.load_tv_data_with_4tasks(root)`（即读取 `records.csv` 元数据行过滤出 `role in {'T', 'V'}` 共 7,112 条白名单索引，仅对该 7,112 条索引切片读取波形、标签与掩码）**，**严禁加载、解码、训练或评分任何 `role == 'E'`（1,776 条）与永久排除集 Georgia 的波形、标签或预测**！

## 一、现象盘点与强强联合机理

1. **批 G 暴露的半截金矿**：官方 12 导联 `ECGFounder` 末层（`stage 6, T=20`）每步 512 ms 严重糊掉单搏；将其切回高 4 倍时间分辨率的冻结中高层 `stage 4`（`C=400, T=79, 128 ms/步`）做最简单的静态搏窗线性读出，**零主干微调就把房早 AP 从 `0.4167` 拉升至 `0.4501`**（超越顶层微调 `0.4315`）。但批 G 仅做静态无序池化，既没建模心搏前后序列上下文，也没把每跳对应的提前/代偿 RR 间期对齐到对应心搏上。
2. **批 P 证实的序列机制上限**：从零训练的深层心搏双窗口＋心搏序列 BiGRU＋门控多实例注意力（`deep_beatmil_wave`）将纯波形房早从 `0.0396` 拉升 7.6 倍至 `0.3026`（真实 RR 对齐胜过 RR 错位 **+16.23 pp**），并再次证实**“几何解耦律”**（端到端硬塞逐搏几何进深层网络会让宏 AP 从 `0.6190` 跌至 `0.5587`）。批 P 唯独受限于 4,700 条小样本从零训练难以追上千万级预训练底盘。
3. **本批精准打中双痛点（FM-BeatMIL）**：直接复用冻结 `ECGFounder` 的 `stage 4`（128 ms/步）高分辨率逐搏表征（并可验证同步融合邻近 `[-1, 0, +1]` 步覆盖 P-QRS-T 约 384 ms 上下文窗，避免漏掉房早 P 波！）＋ 同搏精确对齐的 6 维相对前后 RR 间期 → 轻量化降维投影（`400 → 128` 强正则防过拟合）→ 1–2 层轻量化心搏序列双向 GRU（沿心搏序号捕获提前＋不完全/完全代偿间歇与回归常态模式）→ 病种专属门控多实例注意力（PVC/PAC 抓稀疏异常搏）＋ 冻结全段表征 `h_global`（1024 维线性残差支路兜底 AF/RBBB 持续节律）。保持波形分支纯净，在第二阶段与批 H 双频带局部黎曼引擎解耦融合！

## 二、实验臂与严格反证设计

1. **输入特征缓存（7,112 条开发集一次性提取，零泄漏，严格校验与批 G / 批 N 坐标一致）**：
   - 使用与批 N/P 相同的检测 R 峰与 6 维相对前后 RR 间期（含该搏相对记录中位 RR 的前/后间期比、提前度、代偿度、局部 RR 变化率及有效掩码）；
   - 从官方零重叠冻结 `ECGFounder` 一次前向提取每条记录的 `h_global`（1024 维）与 `stage 4` 特征图（`C=400, T=79`）；按每个 R 峰精确映射时间坐标提取 `[-1, 0, +1]` 三步局部窗口（覆盖约 384 ms，兼顾 P 波与 QRS-T，边界零填充并记录掩码），同时按批 G 同覆盖率循环平移半个中位 RR 生成 `offset_win` 反证缓存；
   - 核查：若 `ECGFounder` 更浅一层 `stage 3`（如 `T=158`, ~64 ms/步）可直接无额外成本抽出，在 Smoke 中打印 `stage 3 / stage 4` 的维度、步长与 P 波覆盖情况，主方案固定使用预登记的 `stage 4` 局部 3 步窗（不事后挑层）。
2. **四路对照与主力臂（先跑 `seed 101` × 3 留一来源折，同容量、同增强/强正则、同早停、同非目标 V 温度校准与零泄漏 `τ*_V`）**：
   - `fm_beatmil_meanpool`（反证 1）：同样 `stage 4` 逐搏表征＋同搏对齐 RR＋心搏序列 BiGRU＋全段残差兜底，但去掉门控多实例注意力改均匀均值池化；
   - `fm_beatmil_rr_shuffled`（反证 2）：与主力臂 100% 相同架构与参数，但将每条记录内的逐搏 RR 特征按固定确定性种子循环打乱（保持掩码不变），严验逐搏对齐因果；
   - `fm_beatmil_offset_win`（反证 3）：与主力臂 100% 相同架构与 RR，但将 `stage 4` 采样中心偏移半个记录中位 RR（保证唯一覆盖步数与真实 R 峰一致），严验 R 峰对齐因果；
   - **`fm_beatmil_aligned`（主力候选）**：`stage 4` 真实 R 峰局部 3 步窗＋同搏对齐 6 维 RR → 投影降维（LayerNorm + Dropout 0.3–0.4）→ 轻量化心搏序列 BiGRU（hidden=64/96）→ PVC/PAC 独立门控多实例注意力 ＋ AF/RBBB 全段残差兜底（保留 `h_global` 残差直连），四任务联合训练（配 BCE + 类别不平衡适度温和加权或标准 BCE 对照，固定轻量超参防过拟合）；
   - **`fm_beatmil_plus_decoupled_riem`（第二阶段解耦融合）**：保持 `fm_beatmil_aligned` 编码纯净，仅用非目标 V 学权将其与批 H 双频带强室早/局部黎曼引擎解耦融合（同时报告单模型表现与双引擎融合后四病种全指标 `AP / F1@τ*_V / Rec@Sp95 / AUROC / Brier`，含主三队列与全四队列分报）。
3. **两阶段执行纪律**：
   - **Stage 1（`seed 101` 单种子快筛）**：过完严格 Smoke（对齐误差 0、偏移覆盖差 0、全段复现误差 `< 1e-5`、双次重放误差 `0.0`、严禁触碰 E/Georgia）后立刻跑全 4 臂 × 3 折与解耦融合评分，算 10,000 次患者组配对 Bootstrap；
   - **Stage 2（唯一且无歧义的条件自动晋级 6 种子）**：严格以顶部 `confirm_criteria` 为唯一判据——仅当 Stage 1 (`seed 101`) 在主三队列 `pooled_3main` 同时满足（AND）：① `fm_beatmil_aligned` 房早 AP `>= 0.475` 且严格高于三路反证（`meanpool` / `rr_shuffled` / `offset_win`）；② 解耦融合接入批 H 双引擎后四病种宏 AP `>= 0.7460` 且室早 `>= 0.802`、房颤 `>= 0.952`，则自动补齐 `seeds 102–106` 全量 6 种子确认并更新配对 Bootstrap；凡不满足上述任一条，立即止损不扩 6 种子，导出完整指标表与分队列误差分析！

## 三、验收与交付标准
- 全部训练、特征缓存、日志与检查点仅写入 LJ `<SERVER_DATA_ROOT>/08_fm_beatmil_pac_upgrade/`；
- 汇总 `summary_fm_beatmil_pac.json`、`tables_fm_beatmil_pac.md` 与 `smoke_fm_beatmil.json` 同步回本机 `.scratch/20261201-fm-highres-beatmil-pac-upgrade/` 并校验双端 SHA-256 一致。

## 判定（2026-12-01 04:16 Stage 1 完结，触发 `falsify_if` 果断止损，双端 SHA-256 核验）

- **总判定：触发预设 `falsify_if`，立即止损、不扩 6 种子（机制计数 `0 → 1` 关闭）！**
- **工程与 Smoke 验收**：7,112 条开发集（0 接触 E/Georgia）特征提取与中心覆盖补验全部通过（`center_coverage_mismatch_count = 0`，3 步零填充边缘截断差中位 `0.0`、最大 `±1` 步，`replay = 0.0`，`global_max_abs_error = 0.0`，脉冲对齐 `[0, 0, 0]`，2 轮训练确定性重放 `0.0`）。
- **Stage 1（`seed 101` × 3 留一折，主三队列 `pooled_3main` 1,556 条）核心结果**：
  - `fm_beatmil_aligned`（主力）：PVC `0.6835` / **PAC `0.4423`**（F1 `0.5077`）/ AF `0.9592` / RBBB `0.6925`；
  - `fm_beatmil_meanpool`（均值反证）：PVC `0.6838` / PAC `0.4422` / AF `0.9593` / RBBB `0.6837`；
  - `fm_beatmil_rr_shuffled`（RR 错位反证）：PVC `0.6860` / PAC `0.4435` / AF `0.9586` / RBBB `0.6953`；
  - `fm_beatmil_offset_win`（偏移窗反证）：PVC `0.6827` / **PAC `0.4613`** / AF `0.9569` / RBBB `0.7023`；
  - 解耦接入批 H `seed 101` 融合核验：四病种宏 AP 仅 **`0.7112`**（PVC `0.7313` / AF `0.9480`），全部低于晋级线（`0.7460 / 0.802 / 0.952`）。
- **根因诊断（有价值的边界证据）**：在约 4,700 条训练记录下，将 `ECGFounder` `stage 4` 宽达 `3×400 = 1,200` 维的逐搏高维表征送入序列 GRU，同时并联 1,024 维 `h_global` 残差时，四路对照（真对齐、均值、打乱 RR、偏移窗）的验证曲线高度趋同（说明高维全局特征主导了拟合、局部心搏序列难以在 61 例稀疏跨院 PAC 上学出稳定超额信号），反而进一步反衬了“低自由度、强物理先验的 25 维局部黎曼事件＋零泄漏医院等权/固定特异度工作点（PAC F1 60.0%）”的简洁有效性。

