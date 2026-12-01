# 手工或数学定义的数字标志物 + 深度学习：结合方式文献调研（面向 ECG PVC 论文路线）

- 调研日期：2026-11-21（台北时间 UTC+8）
- 核实方式：每篇都用 Crossref、出版社页面、PubMed/Europe PMC、NeurIPS 官方论文集或 arXiv 中的至少一种核对过存在性和元数据。正文里的数值都来自摘要、正文或表格原文；查不到的写「无记录」。
- 分区说明：本次没有可靠途径查证 JCR 或中科院分区，所有期刊一律写「分区未核实」。会议只写会议名称。
- 证据用词：【内部验证】、【外部验证】、【统计关联】、【机制假说】，和上一份报告一致。
- 总体结论：
  - 符合主题的 10 篇正式列入：(1) 特征融合 4 篇，(2) 先验/注意力引导 3 篇，(3) 分层/级联 3 篇。另有 PVC/黎曼专节 4 条。
  - 严格满足「2020 年后、ECG、有独立外部验证、报告 ΔAUC + DeLong + NRI/IDI」的只有 Khurshid 2022 一篇。它融合的是临床风险评分，不是波形标志物；而且具体 NRI 数值在补充材料里，本次没有打开。
  - 「辅助任务（auxiliary task）」这一类，本次没有找到在 2020 年后发表于目标级别期刊或会议、并且已核实的 ECG 论文。这一类数量不足，下面如实说明。

---

## 第 1 类：标志物与深度表示做特征融合，并报告相对纯深度模型的增量

### 1.1 On Merging Feature Engineering and Deep Learning for Diagnosis, Risk Prediction and Age Estimation Based on the 12-Lead ECG
- 作者首位：Eran Zvuloni；期刊：IEEE Transactions on Biomedical Engineering，2023，70(7):2227–2236；分区未核实
- 链接：https://doi.org/10.1109/TBME.2023.3239527 （arXiv：https://arxiv.org/abs/2207.06096 ；PubMed 37022038）
- 结合方式：557 个工程特征（feature engineering, FE），包括每导联的 HRV 和形态（MOR）特征以及临床变量，与端到端深度网络（DL）的表示拼接，得到 FE+DL 合并模型，再和单独 FE（随机森林）、单独 DL 比较。
- 外部验证：没有独立中心。巴西 TNMG 数据库约 230 万条 ECG；心律失常任务用 827 条三位专家共识标注的测试集；年龄任务用 CODE-15% 子集，但它属于同一数据库。
- 增量证据：在测试集上做 bootstrap（1000 次、每次 80%）加 t 检验，没有做 DeLong 或 NRI/IDI。
  - AF 风险：AUROC FE 0.86，DL 0.87，FE+DL 0.86。融合相对 DL 的绝对变化 −0.01。
  - 年龄估计：R² DL 0.83，FE+DL 0.83，没有提升。
  - 作者结论：三个任务里，融合都没有超过单独 DL；FE 和 DL 学到的信息可能是冗余的。这是作者的解释，属于【机制假说】。
  - 学习曲线：小样本下 FE 优于 DL；AF 风险任务里，DL 要约 7 倍数据才追平 FE 在 10 万例时的 AUROC 0.85。
- 对我们的意义：这是最直接的「反例」。对 PVC 这类传统诊断任务，手工特征 + DL 在内部 AUC 上很可能没有增量。论文卖点应该放在小样本或外部场景下的稳健性和数据效率，而不是内部 AUC。

### 1.2 ECG-Based Deep Learning and Clinical Risk Factors to Predict Atrial Fibrillation
- 作者首位：Shaan Khurshid；期刊：Circulation，2022，145:122–133；分区未核实
- 链接：https://doi.org/10.1161/CIRCULATIONAHA.121.057480 （PMC8748400）
- 结合方式：深度 ECG 风险（ECG-AI）和手工定义的临床评分 CHARGE-AF 一起放进 Cox 模型，得到 CH-AI。注意这里的「标志物」是临床评分，不是波形特征。
- 外部验证：有。MGH 内部测试，加上两个外部集：BWH（同一医疗系统内的另一家医院）和 UK Biobank（另一国家的队列，并按 2 年风险重新校准）。
- 增量证据：
  - AUROC：

    | 测试集 | CHARGE-AF | ECG-AI | CH-AI |
    |---|---|---|---|
    | MGH | 0.802 | 0.823 | 0.838 |
    | BWH | 0.752 | 0.747 | 0.777 |
    | UKB | 0.732 | 0.705 | 0.746 |

  - 本报告按原文数值换算的 ΔAUC：
    - CH-AI 相对 ECG-AI：MGH +0.015，BWH +0.030，UKB +0.041
    - CH-AI 相对 CHARGE-AF：+0.036，+0.025，+0.014
  - DeLong 检验：无记录（摘要和正文检索段落里都没有出现）。
  - NRI：原文报告了时间依赖 NRI。CH-AI 相对 CHARGE-AF，在标准阈值、高风险阈值和连续风险值下都是有利的重分类，但具体数值在补充表 VII–IX，本次没有打开（无记录）。
  - 校准误差：CH-AI 在 MGH、BWH、UKB 分别为 0.012、0.0108、0.0001。
  - Cox 模型中两者都与结局独立相关（ECG-AI HR 1.85/SD，CHARGE-AF HR 1.97/SD，无交互），属于【统计关联】。
- 对我们的意义：增量报告的规范模板，包括多外部集、ΔAUC、NRI、校准、相关性分析（两个线性预测值的 r 为 0.41–0.66）。

### 1.3 Radiomics-Informed Deep Learning for Classification of Atrial Fibrillation Sub-Types from Left-Atrium CT Volumes（RIDL）
- 作者首位：Weihang Dai；会议：MICCAI 2023（LNCS，pp.153–162）
- 链接：https://doi.org/10.1007/978-3-031-43990-2_15 （arXiv：https://arxiv.org/abs/2308.06933 ；代码：https://github.com/xmed-lab/RIDL ）
- 结合方式：局部影像组学特征（radiomics）和网络低层特征融合；全局影像组学特征和深度特征之间加特征去相关损失（feature de-correlation loss），促使两者互补。
- 外部验证：无。172 名患者，5 折交叉验证。
- 增量证据：消融表，AUC 均值 ± 标准差：

  | 模型 | AUC (%) | 相对纯 DNN 的绝对提升 |
  |---|---|---|
  | 纯 DNN（m3DUNet） | 77.2 ± 1.5 | — |
  | DNN + 局部影像组学 | 78.8 | +1.6 |
  | 朴素拼接（naive concatenation） | 85.8 | +8.6 |
  | RIDL | 86.9 ± 0.6 | +9.7（相对提升约 12.6%） |
  | 最好的纯影像组学（LASSO-LR） | 83.4 | — |

  没有 DeLong 和 NRI/IDI。
- 对我们的意义：「去相关损失」是一种 CS 技巧，专门让手工特征和深度特征互补而不是冗余，正好针对 1.1 指出的冗余问题。不过这篇是影像任务、小样本、没有外部验证，证据只到【内部验证】。

### 1.4 Global ECG Classification by Self-Operational Neural Networks With Feature Injection
- 作者首位：Muhammad Uzair Zahid；期刊：IEEE Transactions on Biomedical Engineering，2023，70(1):205–215；分区未核实
- 链接：https://doi.org/10.1109/TBME.2022.3187874 （arXiv：https://arxiv.org/abs/2204.03768 ）
- 结合方式：1D Self-ONN 学习 R 峰附近的形态表示，再注入（feature injection）基于 RR 间期的时序特征，两者一起送入分类层。
- 外部验证：无。只用 MIT-BIH，按患者间（inter-patient，跨患者）划分。
- 增量证据：
  - 室性异位搏动（VEB，即 PVC 类）precision 94.41%、recall 96.10%、F1 95.2%；SVEB 的 F1 为 82.34%。
  - 有、没有 RR 注入的消融数值：无记录（摘要没有，本次没有核对正文表格）。
  - 没有 ΔAUC、DeLong 或 NRI。
- 对我们的意义：和 PVC 直接相关。RR 和提前性是 PVC 的核心手工标志物，「形态交给网络、时序靠手工注入」是一种轻量的融合写法。

---

## 第 2 类：标志物作为先验、辅助任务或注意力引导

### 2.1 SPD domain-specific batch normalization to crack interpretable unsupervised domain adaptation in EEG（TSMNet）
- 作者首位：Reinmar J. Kobler；会议：NeurIPS 2022
- 链接：https://proceedings.neurips.cc/paper_files/paper/2022/hash/28ef7ee7cd3e03093acc39e1272411b7-Abstract-Conference.html （arXiv：https://arxiv.org/abs/2206.01323 ；代码：https://github.com/rkobler/TSMNet ）
- 结合方式：把黎曼几何的切空间映射（tangent space mapping, TSM）作为网络结构先验。卷积提取特征后做协方差池化，得到 SPD 矩阵；再经过「SPD 域特异动量批归一化」（SPDDSMBN），按每个域的 Fréchet 均值和方差把 SPD 特征对齐成域不变；最后用 LogEig 进入切空间分类。整个流程端到端训练。
- 外部验证：跨会话（inter-session）和跨被试（inter-subject）迁移，在 6 个 EEG BCI 数据库上做。这相当于「留出域」测试，但它是 EEG，不是临床中心。
- 增量证据：作者称在跨会话和跨被试迁移上达到当时最优，并且模型本身可解释；具体数值本次没有逐项核对（无记录）。没有 DeLong 或 NRI。
- 对我们的意义：本次检索里和「跨院不涨」最对口的数学标志物方法。它把「每家医院一个域」的协方差分布偏移，用黎曼均值重新中心化（re-centering）来消除。代码现成，也有 SPD Learn 库的实现。

### 2.2 MAtt: A Manifold Attention Network for EEG Decoding
- 作者首位：Yue-Ting Pan；会议：NeurIPS 2022
- 链接：https://proceedings.neurips.cc/paper_files/paper/2022/hash/c981fd12b1d5703f19bd8289da9fc996-Abstract-Conference.html （arXiv：https://arxiv.org/abs/2210.01986 ；代码：https://github.com/CECNL/MAtt ）
- 结合方式：把深度特征转成 SPD 协方差矩阵，在黎曼 SPD 流形上做注意力（manifold attention），使用 Log-Euclidean 距离，几何结构直接作为注意力机制的先验。
- 外部验证：无独立中心，是 EEG 公开数据集上的评测。
- 增量证据：作者称在时间同步和非同步 EEG 数据集上都优于主流 DL 方法；具体数值本次没有核对（无记录）。
- 对我们的意义：如果想把 12 导联协方差结构嵌进深度网络，而不是只做后期拼接，这是现成的结构模板。

### 2.3 MINA: Multilevel Knowledge-Guided Attention for Modeling Electrocardiography Signals
- 作者首位：Shenda Hong；会议：IJCAI 2019（早于 2020 年，按「代表性方法」例外列入）
- 链接：https://arxiv.org/abs/1905.11333 （arXiv 页面注明 Published in IJCAI 2019；会议正式 DOI 本次没有核实）
- 结合方式：先手工提取三个层级的医学知识特征：心搏级（QRS、异常波形）、节律级（RR 变异）、频率级（分频带能量）。用这些特征引导注意力权重（knowledge-guided attention）。
- 外部验证：无，单一真实数据集。
- 增量证据：PR-AUC 0.9436，比最好的基线高 5.51%（原文写法，没有说明是绝对还是相对）；作者还报告了对加噪和基线漂移的稳健性。没有 DeLong 或 NRI。
- 对我们的意义：PVC 的判据（宽 QRS、提前、代偿间歇）可以直接写成节律级和心搏级的注意力先验。不过这篇年份偏早，证据只到【内部验证】。

> 本类空缺说明：「把手工标志物当作辅助回归任务（auxiliary task / multi-task）」的 ECG 工作，本次只检索到 arXiv 预印本（例如 arXiv:2508.11656，在 PTB-XL 上用 QT 或 QRS 回归预训练后，测试 AUC 从 0.884 升到约 0.89–0.906），以及非目标级别的会议论文。按规则没有正式列入。

---

## 第 3 类：分层或级联模型

### 3.1 Cardiologist-level interpretable knowledge-fused deep neural network for automatic arrhythmia diagnosis（SJTU-ECGNet）
- 作者首位：Yanrui Jin；期刊：Communications Medicine，2024，4:31；分区未核实
- 链接：https://doi.org/10.1038/s43856-024-00464-4
- 结合方式：级联。第一级是 CNN、残差块、BiLSTM 和注意力组成的深度网络，做多标签诊断；第二级是基于 RR 间期等临床判据的医学知识后处理模块（medical post-processing），专门纠正深度网络在窦性心律失常上的错误。
- 外部验证：
  - 来自 272,753 名患者的中国数据，划出 1,261 条由三位心内科医生独立标注的隐藏集。
  - 另有 131,461 条 ECG 作为外部测试集；它是否来自独立中心，本次没有确认（无记录）。
  - 还在 MIT-BIH、CODE、PTB-XL 三个公开库上验证了泛化。
- 增量证据：
  - 隐藏集 6 类心律失常：F1 83.51%，平均 AUROC 0.977，准确率 93.74%。同一隐藏集上，三位医生平均准确率 84.30%，复现的 ResNet 为 73.83%，VGG 为 76.84%。
  - 有、没有知识模块的具体差值：无记录，原文只做了定性描述「能有效纠正」。
  - 没有 DeLong 或 NRI。
- 对我们的意义：「深度网络加规则纠错」的级联结构，跟 PVC「宽 QRS、提前、代偿间歇」的判据天然契合；而且是国内大规模数据，可以直接对标。

### 3.2 Improving explainability of deep neural network-based electrocardiogram interpretation using variational auto-encoders（FactorECG）
- 作者首位：Rutger R. van de Leur；期刊：European Heart Journal – Digital Health，2022，3:390–404；分区未核实
- 链接：https://doi.org/10.1093/ehjdh/ztac038 （PMC9707974）
- 结合方式：分层。第一层用 β-VAE 把中位心搏（median beat）压缩成 21 个可解释的生成因子（FactorECG），这可以看作「数据驱动但可解释的数字标志物」。第二层把这些因子送入逻辑回归或 XGBoost 等透明模型。
- 外部验证：有。UK Biobank 人群队列，4,855 人，与训练用的学术医院人群差异很大，任务是检测 EF <40%。
- 增量证据：与黑箱 DNN 对比，AUROC 如下：

  | 任务 | FactorECG | 黑箱 DNN | 数据 |
  |---|---|---|---|
  | 常规 ECG 解读 | 0.94 | 0.96 | 内部 |
  | 低 EF 检测 | 0.90 | 0.91 | 内部 |
  | 1 年死亡预测 | 0.76 | 0.75 | 内部 |
  | 低 EF 检测（EF <40%） | 0.89（0.84–0.95） | 0.86（0.76–0.94） | 外部（UKB） |

  外部 AUPRC：FactorECG 0.06，DNN 0.12，外部阳性率只有 0.62%。也就是说 AUROC 略高，AUPRC 反而更低。没有 DeLong 或 NRI。
- 对我们的意义：「可解释因子 + 简单模型」在外部的 AUROC 不输黑箱，但 AUPRC 可能更差。这直接提醒我们：AP 和 AUROC 要一起报告。

### 3.3 Robust PVC Identification by Fusing Expert System and Deep Learning
- 作者首位：Zhipeng Cai；期刊：Biosensors，2022，12(4):185（MDPI）；分区未核实
- 链接：https://doi.org/10.3390/bios12040185 （PMC9025768）
- 结合方式：级联。第一级用 LSTM 自编码器提取心搏特征，K-means 聚类得到模板；第二级用专家规则，根据模板匹配（互相关、面积差、能量差）和 RR 节律判定 PVC。
- 外部验证：跨数据库（MIT-BIH、INCART），加上 CPSC2020 隐藏测试集。
- 增量证据：INCART 上 PVC Se 87.92%、P+ 93.18%；CPSC2020 隐藏集 PVC 得分在开源代码中排第一。和纯 DL 的直接对比：无记录。
- 对我们的意义：PVC 专用，并且跨库稳定。

---

## 专节：PVC 与黎曼几何心电（不完全满足年份或分区要求也列出）

| 工作 | 出处 | 链接 | 要点 | 核实情况 |
|---|---|---|---|---|
| Riemannian Prediction of Anatomical Diagnoses in Congenital Heart Disease Based on 12-Lead ECGs（Alkan M） | IEEE ISBI 2024，pp.1–5 | https://doi.org/10.1109/ISBI56570.2024.10635164 | 12 导联空间协方差得到 SPD 矩阵，投影到「各类别自己的黎曼均值」的切空间，再做沿测地线的协方差增强（covariance augmentation）。作者称明显优于传统 ML 和基于时间序列的 DL。外部验证：无记录 | Crossref 已核实；具体数值无记录 |
| Predicting cardiopulmonary exercise testing outcomes in congenital heart disease through multimodal data integration and geometric learning（Alkan M） | Scientific Reports 2026，16:9910 | https://doi.org/10.1038/s41598-026-38687-1 | 12 导联 ECG 和临床文本各自的协方差都放在黎曼空间处理，再加协方差增强，预测心肺运动试验（CPET）结局。消融显示优于传统方法 | Crossref 和 Europe PMC 已核实；分区未核实；数值无记录 |
| Riemannian ElectroCardioGraphic Signal Classification（Appriou A, Lotte F） | Communications in Computer and Information Science 2024 | https://doi.org/10.1007/978-3-031-63848-0_3 | 作者称是首个 ECG 切空间分类器（tangent space classifier, TSC），任务是认知负荷分类。HAL 预印本数据：120 秒窗口下 TSC 65.3%，SVM 57.8% | OpenAlex 已核实元数据；出版社页面反爬没能打开；任务不是心脏疾病 |
| MultiQRSNet: a deep learning approach for high-accuracy localization of outflow tract ventricular premature contractions using 12-lead ECG | Europace 2026，28(suppl 1)，会议摘要 | https://pmc.ncbi.nlm.nih.gov/articles/PMC13300315/ | PVC 起源定位。12 导联加上手工定义的归一化最大偏转指数（Maximum Deflection Index, MDI），组成 13 通道输入，是一种「输入层融合」。主队列 129 人，另一家医院 50 人做外部验证，RVOT/LVOT 外部 ACC 96.99%；XGBoost 对比 89.64%（内部） | Europe PMC 已核实；这是会议摘要不是全文，需谨慎引用；DOI 无记录 |
| Cai 2022（见 3.3）、Zahid 2023（见 1.4） | — | — | PVC 和 VEB 专用 | 见上文 |

在本次检索范围内，没有找到「把黎曼几何或 SPD 协方差用于 PVC 检测或起源定位」的论文（无记录）。如果做成，有可能是一个空白点。这只是检索层面的判断，不代表一定没有人做过。

---

## 汇总表

| # | 论文 | 类别 | 模态 | 外部验证 | 增量证据（相对纯 DL） |
|---|---|---|---|---|---|
| 1.1 | Zvuloni, TBME 2023 | 融合 | ECG | 无独立中心 | AF AUROC 0.87 → 0.86，无提升；bootstrap t 检验 |
| 1.2 | Khurshid, Circulation 2022 | 融合（临床评分） | ECG | BWH、UKB | ΔAUC +0.015 / +0.030 / +0.041；NRI 有利但数值无记录；DeLong 无记录 |
| 1.3 | Dai, MICCAI 2023 | 融合 + 去相关 | CT | 无 | AUC 77.2 → 86.9（+9.7） |
| 1.4 | Zahid, TBME 2023 | 融合（RR 注入） | ECG | 无 | 消融无记录 |
| 2.1 | Kobler, NeurIPS 2022 | 黎曼先验 + 域对齐 | EEG | 跨被试/会话 | 数值无记录 |
| 2.2 | Pan, NeurIPS 2022 | 流形注意力 | EEG | 无 | 数值无记录 |
| 2.3 | Hong, IJCAI 2019 | 知识引导注意力 | ECG | 无 | PR-AUC +5.51% |
| 3.1 | Jin, Commun Med 2024 | 级联（DL → 规则） | ECG | 隐藏集、公开库（外部集是否独立中心无记录） | 模块消融数值无记录 |
| 3.2 | van de Leur, EHJ-DH 2022 | 分层（VAE 因子 → 透明模型） | ECG | UKB | 外部 AUROC 0.89 对 0.86；AUPRC 0.06 对 0.12 |
| 3.3 | Cai, Biosensors 2022 | 级联（DL 聚类 → 专家规则） | ECG | 跨库 | 与纯 DL 对比无记录 |

各类篇数：第 1 类 4 篇，第 2 类 3 篇（其中 1 篇早于 2020 年），第 3 类 3 篇，共 10 篇；另加 PVC/黎曼专节 4 条。
Frontiers 系列：本次正式列表中没有 Frontiers 文章。Scientific Reports 和 MDPI Biosensors 已标注分区未核实。

---

## 对我们 ECG PVC 路线的借鉴（按优先级）

**1. 先用规范方式检验「手工 PVC 标志物 + DL」到底有没有增量，增量要在外部集上算（对应 1.1、1.2、1.3、3.2）**
- 道理：1.1 是反例，说明传统诊断任务里融合往往没有增量。1.2 给出报告模板：多外部集、ΔAUC、NRI、校准。3.2 提醒 AUROC 和 AUPRC 可能走向相反。
- 最小实验：
  - 手工特征：QRS 时限、提前指数（coupling interval / 前 RR）、代偿间歇、与本人主导模板的相关系数（参照 3.3）。
  - 三个模型：DL alone、FE alone（LightGBM）、FE+DL 拼接。
  - 在「公开库 → 绍兴、宁波」的留一来源设置下，报告：ΔAUC（DeLong 检验）、ΔAP、连续 NRI 和 IDI、校准斜率。
  - 加一条学习曲线（训练量 10%、30%、100%）。
- 判断标准：外部 ΔAUC 的 95%CI 跨 0，就不把「融合」当创新点，改讲「数据效率」或「可解释性」。

**2. 把 12 导联协方差（SPD）做成数学标志物，并按医院做黎曼重新中心化，直接针对跨院漂移（对应 2.1、专节 Alkan ISBI 2024、Appriou 2024、2.2）**
- 道理：2.1 证明，「每个域按自己的黎曼均值对齐」能在 EEG 的跨被试、跨会话迁移上明显改善性能。ECG 的设备和人群差异，同样会体现为导联间协方差结构的偏移；这一点在 ECG 上是否成立，目前属于【机制假说】。
- 最小实验：用 pyRiemann 计算每条记录或每个 PVC 心搏窗口的 12×12 协方差，做切空间投影，再用逻辑回归分类。比较「全局参考点」和「按医院 re-centering」两种做法的外部 AUROC 和 AP。re-centering 只用目标院的无标签数据，要在文中声明这属于无监督域适应（UDA）。如果有效，再升级到 TSMNet 端到端。
- 成本：低，只用 CPU，约 3–5 天。目前检索不到黎曼几何用于 PVC 的工作，有可能成为创新点。

**3. 级联：深度模型给候选，PVC 规则做第二级纠错（对应 3.1、3.3、1.4）**
- 道理：3.1 用 RR 规则纠正 DNN 的节律错误；3.3 用模板加节律规则判 PVC，跨库稳定。规则来自临床判据，可能比网络更不容易受来源影响（【机制假说】）。
- 最小实验：现有 DL 输出概率后，对「提前指数 < 阈值且 QRS 宽」等规则不一致的样本做否决或加权，阈值只在训练域确定。统计外部集上被纠正和被误伤的样本数，以及 AUROC 和 AP 的变化。
- 成本：低，约 2–3 天，不需要重训模型。

**4. 把 PVC 判据写成注意力先验或辅助任务（对应 2.3、2.2、1.3 的去相关损失）**
- 道理：MINA 式的知识引导注意力，或者增加一个「预测 QRS 时限和提前指数」的辅助回归头，可以约束网络关注 PVC 相关区域。但这一类在 2020 年后的高水平 ECG 论文证据不足（本次检索空缺），只能作为探索方向。
- 最小实验：在现有骨干网络上加一个辅助回归头（损失权重取 0.1–0.5），或者在 FE+DL 融合上加去相关损失（参照 1.3）。在留一来源设置下，比较外部 AUROC 和 AP，跑 3 个种子。
- 成本：中，约 1–2 周，需要 GPU。

**5. 写作上按增量证据的标准格式报告（对应 1.2、3.2）**
- 每个新增标志物都要报告：外部 ΔAUC（95%CI，DeLong）、ΔAP 和阳性率、NRI/IDI、校准；并给出标志物和 DL 输出的相关性（1.2 报告了 r，用来说明两者互补而不是冗余）。
- 增量必须在外部集上成立，才能写成「可泛化的数字标志物」；只在内部成立的，就如实写成内部验证。

---

### 核实受限条目
- Khurshid 2022：NRI 具体数值在补充表 VII–IX，没有打开；DeLong 无记录。
- Kobler 2022 和 MAtt 2022：只核实了论文页面和摘要，具体性能数值没有核对。
- MINA：arXiv 标注发表于 IJCAI 2019，会议 DOI 没有核实；年份早于 2020。
- Jin 2024：知识模块的消融数值、131,461 条外部测试集是否来自独立中心，都没有确认。
- Zahid 2023：RR 注入的消融数值没有核对。
- Appriou 2024（CCIS）：出版社页面反爬，只通过 OpenAlex 核实；数值来自 HAL 预印本。
- MultiQRSNet：是 Europace 增刊里的会议摘要，不是全文。
- 所有期刊分区：未核实。
