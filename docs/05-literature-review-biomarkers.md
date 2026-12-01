# 12 导联 ECG 判别室性早搏（PVC）的数字标志物：文献调研

- 调研日期：2026-11-21（台北时间 UTC+8）
- 检索方式：WebSearch / WebFetch，加 Crossref、OpenAlex 和 arXiv 元数据核对。每篇的 DOI 都在 Crossref 或 OpenAlex 查到了登记记录，也打开过出版社页面、PMC/PubMed 或 arXiv 页面确认。
- 检索词（英文）：PVC origin localization RVOT LVOT 12-lead ECG machine learning external validation；AI-ECG sinus rhythm PVC；domain generalization ECG cross-dataset PTB-XL Chapman Ningbo；leave-source-out cross-validation ECG；inter-patient PVC handcrafted features cross-database
- 时间范围：2021–2026。数据集论文和报告规范不算进 15 篇代表作，单独列出。
- 证据分级用词（全文统一）：
  - 【内部验证】：同一数据来源内留出或交叉验证
  - 【外部验证】：在独立医院、数据库或国家的数据上测试
  - 【前瞻/在线】：部署后在新数据上前瞻测试
  - 【统计关联】：多变量回归或 Cox 模型中的独立关联
  - 【机制假说】：作者或本报告的推测，没有实验证明
  - 【临床证据】：随机对照或干预结局证据。本次 15 篇里没有一篇达到这一级。

---

## 一、代表作一览（15 篇）

### A. PVC 起源定位（origin localization）与 PVC 相关预测

**1. A High-Precision Machine Learning Algorithm to Classify Left and Right Outflow Tract Ventricular Tachycardia**
- 作者首位：Jianwei Zheng；期刊：Frontiers in Physiology，2021，12:641066
- 链接：https://doi.org/10.3389/fphys.2021.641066
- 方法：非深度学习。每位患者取一个窦性 QRS 和一个 PVC/VT QRS，自动提取约 160 万个形态特征，用 XGBoost（极端梯度提升）判别 RVOT 和 LVOT。用 SHAP 做特征重要性。
- 数据与验证：420 名消融成功的患者（宁波第一医院相关团队），按患者随机分成训练 340、验证 38、测试 42。【内部验证】，没有外部验证。
- 主指标：测试集 ACC 97.62%（95%CI 87.44–99.99），AUC 98.99，SE 96.97，SP 100。
- 可借鉴：用消融成功位点作金标准标签；同时输入「窦性心搏 + PVC 心搏」做对照特征；用验证集确定阈值（cutoff），测试集不动。注意测试集只有 42 人，置信区间很宽。

**2. A High Precision Machine Learning-Enabled System for Predicting Idiopathic Ventricular Arrhythmia Origins**
- 作者首位：Jianwei Zheng；期刊：Frontiers in Cardiovascular Medicine，2022，9:809027
- 链接：https://doi.org/10.3389/fcvm.2022.809027
- 方法：非深度学习。从 12 导联 ECG 自动提特征，网格搜索比较 98 个机器学习模型，Extremely Randomized Trees（极端随机树）最好。按 4 个层级做分类，从 3 个大区到 21 个解剖位点。
- 数据与验证：545 名患者、18,612 条记录。原文明确说训练、验证、测试集之间没有同一患者的记录（患者级划分）。【内部验证】，没有外部验证。
- 主指标：21 位点 ACC 98.24%（测试集）；其余 3 个方案 ACC 和 F1 都超过 99%。
- 可借鉴：分层级的标签体系（hierarchical labels）；患者级划分的写法可以直接参考。这么高的准确率只来自单一来源，正好说明为什么必须做外部验证。

**3. A "two-step classification" machine learning method for non-invasive localization of premature ventricular contraction origins based on 12-lead ECG**
- 作者首位：Yiwen Wang；期刊：Journal of Interventional Cardiac Electrophysiology，2023，67(3):457–470
- 链接：https://doi.org/10.1007/s10840-023-01551-7
- 方法：非深度学习。少量手工特征（含 Peak_index 等 6 个特征），先做 11 区多分类，再对容易混淆的相邻区域做二分类。
- 数据与验证：249 名患者；外部验证：无记录。
- 主指标：ACC 从 75.87% 升到 76.84%；把相邻区域算对时的 rank accuracy 为 93.49%。
- 可借鉴：多分类精细定位的真实难度（约 77%）远低于二分类论文报告的 95% 以上，可以作为合理的预期。另外，「相邻区域算对」这种贴近临床的容错指标值得借用。

**4. Training machine learning models with synthetic data improves the prediction of ventricular origin in outflow tract ventricular arrhythmias**
- 作者首位：Ruben Doste；期刊：Frontiers in Physiology，2022，13:909372
- 链接：https://doi.org/10.3389/fphys.2022.909372
- 方法：用 16 个患者特异几何模型做电生理仿真，生成 2,496 条合成 12 导联 ECG。分两条路线训练分类器：原始信号和熵排序的特征。
- 数据与验证：【外部验证】，用两家不同医院共 365 名患者的临床数据作测试集。
- 主指标：只用合成数据训练时，两个外部集 ACC 为 0.86 和 0.84；只用真实 ECG 训练时为 0.84 和 0.76。V2 是最有用的单导联。
- 可借鉴：这是本次检索中少数直接回答「跨中心能不能涨」的 PVC 起源论文。摘要还明确指出，传统手工 ECG 判据换数据集后准确率会下降。仿真数据起到「覆盖解剖变异」的作用。为什么合成数据能提升泛化，目前只是【机制假说】。

**5. Development of a Visualization Deep Learning Model for Classifying Origins of Ventricular Arrhythmias**
- 作者首位：Kazutaka Nakasone；期刊：Circulation Journal，2022，86:1273–1280
- 链接：https://doi.org/10.1253/circj.cj-22-0065
- 方法：1D CNN 判别 RVOT 和 LVOT，用 Grad-CAM 显示各导联和波形的贡献。
- 数据与验证：80 名消融患者，神户大学单中心。【内部验证】，外部验证无记录。
- 主指标：ACC 89.4%（88.2–90.6），Recall 95.2%，优于传统判别算法。
- 可借鉴：可解释性的写法是把模型关注的导联（RVOT 偏 aVR/aVL/aVF，LVOT 偏 V1–V3）和已知电生理判据对照。和传统算法做头对头比较，是审稿人认可的基线。

**6. Learning to Disentangle Inter-Subject Anatomical Variations in Electrocardiographic Data**
- 作者首位：Prashnna K. Gyawali；期刊：IEEE Transactions on Biomedical Engineering，2022，69(2):860–870
- 链接：https://doi.org/10.1109/TBME.2021.3108164
- 方法：先建 SimECG 仿真数据集（解剖生成因子可控），再用 Indian Buffet Process 先验的 VAE 把解剖变异和任务相关因子解耦（disentanglement），用于定位心室激动起源。
- 数据与验证：仿真数据，加上 39 名患者的临床起搏标测（pace-mapping）数据，按患者划分（训练 22 人、验证 5 人、测试 12 人）。【内部验证】。
- 主指标：解耦分数 92.1%。真实数据上比基线 CNN 提高约 7.2%，比标准生成模型提高约 3.6%。摘要没有说明这是绝对还是相对提升，这里照原文写。
- 可借鉴：把「个体间解剖差异」当作要剥离的干扰因子。这和跨医院泛化的思路一致：把「医院/设备」当作干扰因子剥离。

**7. A Novel ECG-Based Deep Learning Algorithm to Predict Cardiomyopathy in Patients With Premature Ventricular Complexes**
- 作者首位：Joshua Lampert；期刊：JACC: Clinical Electrophysiology，2023，9:1437–1451
- 链接：https://doi.org/10.1016/j.jacep.2023.05.025
- 方法：深度学习，从有 PVC 的 12 导联 ECG 预测 6 个月内 LVEF ≤40%。用 Grad-CAM 做解释，再把模型输出、PVC 负荷和人口学变量一起放进多变量 Cox 模型。
- 数据与验证：同一医疗系统（Mount Sinai）的 5 家医院。1 家医院做训练和内部测试，用 group shuffle split 按患者分组；另外 4 家医院合并做【外部验证】。
- 主指标：内部 AUROC 0.79（0.77–0.81）；外部 AUROC 0.85（0.83–0.87），AUPRC 0.82。按性别、种族分亚组报告。在 Cox 模型中，模型阳性和 PVC 负荷互相独立地与结局相关【统计关联】。
- 可借鉴：这篇的外部验证设计最完整：分医院外部验证、亚组、Cox 独立性、可解释性都有。Grad-CAM 显示模型主要看窦性心搏的 QRS 到 ST 段，而不是 PVC 形态，这属于【模型解释】，不是机制证明。外部指标高于内部，可能和外部人群的患病率或病例构成不同有关，这是本报告的推测【机制假说】。

**8. Robust PVC Identification by Fusing Expert System and Deep Learning**
- 作者首位：Zhipeng Cai；期刊：Biosensors，2022，12(4):185
- 链接：https://doi.org/10.3390/bios12040185 （出版社页面拒绝脚本访问，已在 PMC 打开确认：https://pmc.ncbi.nlm.nih.gov/articles/PMC9025768/ ）
- 方法：混合方法。LSTM 自编码器提取心搏特征，K-means 聚类得到模板；最终判 PVC 靠专家规则，包括模板匹配（互相关、面积差、能量差）和节律（RR）特征。
- 数据与验证：MIT-BIH 和 INCART 跨库测试，再加 CPSC2020 隐藏测试集【外部验证：跨数据库】。
- 主指标：INCART 上 PVC Se 87.92%、P+ 93.18%、ACC 97.89%；在 CPSC2020 隐藏测试集上，PVC 得分在开源代码中排第一。
- 可借鉴：「模板 + 节律规则」的可解释 PVC 判别，换数据库后表现依然稳定。这类形态学和节律特征（提前指数、代偿间歇、与本人主导模板的相似度）适合作为数字标志物的骨架。

### B. 跨库/跨中心泛化与外部验证方法学

**9. Issues in the automated classification of multilead ECGs using heterogeneous labels and populations（PhysioNet/CinC Challenge 2021）**
- 作者首位：Matthew A. Reyna；期刊：Physiological Measurement，2022，43:084001
- 链接：https://doi.org/10.1088/1361-6579/ac79fd （已在 PMC 打开：https://pmc.ncbi.nlm.nih.gov/articles/PMC9469795/ ）
- 方法：国际挑战赛总结。10 个国际来源、131,149 条 12 导联 ECG（含 PTB-XL、Chapman-Shaoxing、Ningbo、CPSC 等），隐藏测试集包含未公开的数据库；赛后又做了半共识投票集成（semi-consensus voting）。
- 数据与验证：【外部验证】，隐藏的跨来源测试集，68 支队伍、1,056 个算法。
- 主指标：挑战赛自定义加权得分。核心结论：不同测试库之间的性能差异，大于不同导联组合之间的差异，说明泛化是比导联选择更大的难题；投票集成提升 3.5%。
- 可借鉴：原文列出跨库差异的来源：人群表型、临床标注习惯、硬件滤波、厂商预处理、导联推导方式，以及标签有的是机器生成、有的经单人或多人判读。这几乎就是「本地涨、外部不涨」的排查清单。

**10. Empirical investigation of multi-source cross-validation in clinical ECG classification**
- 作者首位：Tuija Leinonen；期刊：Computers in Biology and Medicine，2024，183:109271
- 链接：https://doi.org/10.1016/j.compbiomed.2024.109271 （预印本 https://arxiv.org/abs/2403.15012 ）
- 方法：在 PhysioNet/CinC 2021 加 Shandong Provincial Hospital 的数据上，系统比较 K-fold CV 和留一来源交叉验证（leave-source-out CV）。
- 数据与验证：多来源数据，实验本身就是关于外部验证设计的。
- 主指标：K-fold（单来源或多来源都一样）会系统性高估模型在新医院的性能；leave-source-out 的估计偏差接近 0，但方差更大。另有一个附带实验：用 ECG + 年龄 + 性别预测数据来源，准确率 0.973，而「永远猜最大类」的基线只有 0.424。
- 可借鉴：「本地 AP 涨」很可能是 K-fold 或随机划分带来的乐观估计。ECG 本身就能高度识别出自哪个来源，说明模型可能在学来源相关的捷径（shortcut）。这一点对 PVC 是否成立，属于【机制假说】，需要自己的数据来验证。

**11. Towards Domain Generalization for ECG and EEG Classification: Algorithms and Benchmarks**
- 作者首位：Aristotelis Ballas；期刊：IEEE Transactions on Emerging Topics in Computational Intelligence，2023
- 链接：https://doi.org/10.1109/TETCI.2023.3306253 （arXiv：https://arxiv.org/abs/2303.11338 ；代码：https://github.com/aristotelisballas/biodg ）
- 方法：把 CV 领域的域泛化（domain generalization, DG）算法（ERM、IRM、MMD、Deep CORAL、RSC）移植到一维生理信号，建 BioDG 基准；作者另提一个多层表征模型。
- 数据与验证：ECG 部分用 PhysioNet 2020 的多来源数据，按来源留出【外部验证：留一域】。
- 主指标：作者模型优于上述基线（具体数值本次没有逐项核对，无记录）。
- 可借鉴：现成的 DG 基准代码可以直接接入我们的「公开库 → 绍兴/宁波」设置，省去自己实现 IRM、CORAL 等算法。

**12. CLOCS: Contrastive Learning of Cardiac Signals Across Space, Time, and Patients**
- 作者首位：Dani Kiyasseh；会议：ICML 2021（PMLR 139:5606–5615）
- 链接：https://proceedings.mlr.press/v139/kiyasseh21a.html
- 方法：自监督对比学习（self-supervised contrastive learning）。以同一患者在不同时间段、不同导联的信号作正样本对，使用患者级 NCE 损失。
- 数据与验证：多个公开 ECG 库（具体组合见原文），下游做线性评估和微调。【内部验证】。
- 主指标：优于 BYOL 和 SimCLR；只用 25% 标签就能取得较好的泛化表现（摘要原话；具体数值本次没有核对，无记录）。
- 可借鉴：可以用医院大量无标签 ECG 做自监督预训练，让表征适应目标域，同时不需要目标域标签。

**13. Analysis of a Deep Learning Model for 12-Lead ECG Classification Reveals Learned Features Similar to Diagnostic Criteria**
- 作者首位：Theresa Bender；期刊：IEEE Journal of Biomedical and Health Informatics，2024，28:1848–1859
- 链接：https://doi.org/10.1109/JBHI.2023.3271858
- 方法：用 Integrated Gradients 和 LRP 对 12 导联分类模型做归因，在 CPSC2018 和 PTB-XL 上检查归因是否符合临床判据。
- 数据与验证：两个公开库。这项研究属于可解释性分析，不是外部验证。
- 主指标：定性结论。房颤的归因落在 P 波缺失和 V1 的 f 波；LBBB 的归因落在宽 QRS 和不一致的 T 波。
- 可借鉴：可解释性怎么写才有说服力：把归因和教科书判据做系统对照，而不是只放几张热图。对 PVC 来说，可以对照宽 QRS、提前出现、代偿间歇、T 波反向等判据。

### C. ECG 数字标志物的「范式」论文（研究组织方式可借鉴）

**14. Artificial intelligence-enabled electrocardiogram for mortality and cardiovascular risk estimation（AIRE）**
- 作者首位：Arunashis Sau；期刊：The Lancet Digital Health，2024，6:e791–e802
- 链接：https://doi.org/10.1016/S2589-7500(24)00172-9
- 方法：深度学习加离散时间生存模型（discrete-time survival），用单份 ECG 输出个体生存曲线；再用 PheWAS 和 GWAS 寻找生物学通路。
- 数据与验证：BIDMC 1,163,401 份 ECG、189,539 名患者用于开发；在美国、巴西、英国（UK Biobank）的 5 个队列做跨国【外部验证】。
- 主指标：全因死亡 C-index 内部 0.775，外部 0.638–0.773；未来室性心律失常 C-index 内部 0.760，UKB 0.719。
- 可借鉴：数字标志物论文的标准结构：开发、多国外部验证、和传统风险因素比较、生物学合理性。其中 GWAS/PheWAS 只提供【统计关联】和【机制假说】层级的生物学合理性，不是因果机制。外部 C-index 掉到 0.638，说明跨队列衰减很常见，论文应该如实报告。

**15. Practical intelligent diagnostic algorithm for wearable 12-lead ECG via self-supervised learning on large-scale dataset**
- 作者首位：Jiewei Lai；期刊：Nature Communications，2023
- 链接：https://doi.org/10.1038/s41467-023-39472-8
- 方法：658,486 份可穿戴 12 导联 ECG，其中 493,948 份无标签，用于自监督预训练；4 种数据增强；识别 60 种诊断。
- 数据与验证：离线测试；2 个月在线测试【前瞻/在线】；另在 CPSC2018 上做外部比较【外部验证】。
- 主指标：离线平均 AUROC 0.975、F1 0.575；在线 SE 0.736、SP 0.954、F1 0.468；CPSC2018 平均 F1 0.839。
- 可借鉴：从离线到在线，F1 从 0.575 掉到 0.468（绝对下降 0.107，相对下降约 19%）。这说明部署时的分布偏移（distribution shift）客观存在，好论文会主动报告这个落差。国内大规模无标签数据加自监督预训练，这条路线和我们的情况接近。

### 数据集与报告规范（不算进 15 篇）

| 类别 | 文献 | 链接 |
|---|---|---|
| 数据集 | Zheng J 等，A 12-Lead ECG database to identify origins of idiopathic ventricular arrhythmia containing 334 patients，Scientific Data 2020 | https://doi.org/10.1038/s41597-020-0440-8 |
| 数据集 | Wagner P 等，PTB-XL, a large publicly available electrocardiography dataset，Scientific Data 2020 | https://doi.org/10.1038/s41597-020-0495-6 |
| 基准 | Strodthoff N 等，Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL，IEEE JBHI 2021，25:1519–1528 | https://doi.org/10.1109/JBHI.2020.3022989 |
| 综述 | Yang R 等，Machine Learning for Localization of Premature Ventricular Contraction Origins: A Review，PACE 2024，47:1481–1491 | https://doi.org/10.1111/pace.15089 |
| CS 方法学 | Gulrajani I, Lopez-Paz D，In Search of Lost Domain Generalization，ICLR 2021 | https://arxiv.org/abs/2007.01434 |
| 报告规范 | Collins GS 等，TRIPOD+AI statement，BMJ 2024;385:e078378 | https://doi.org/10.1136/bmj-2023-078378 |
| 报告规范 | Tejani AS 等，CLAIM: 2024 Update，Radiology: Artificial Intelligence 2024;6:e240300 | https://doi.org/10.1148/ryai.240300 |
| 跨库实证 | Plagwitz L 等，The Necessity of Multiple Data Sources for ECG-Based Machine Learning Models，Stud Health Technol Inform 2023 | https://doi.org/10.3233/SHTI230059 |

关于 Gulrajani 2021：结论是在严格的模型选择下，经过仔细调参的 ERM 在多个 DG 基准上和各种 DG 算法相当，按作者的说法，没有方法明显胜出。这是 CS 领域的【真实实验结果】。
关于 Plagwitz 2023：跨 PTB-XL、Chapman、Georgia 三库训练和测试，在「已见过的库」上的平衡准确率始终高于「未见过的库」，差值 0.04–0.08。
补充线索：MultiQRSNet（PMC13300315，129 人主队列加另一医院 50 人外部队列，RVOT/LVOT 外部 ACC 96.99%，同时和 XGBoost 对比）。期刊和年份本次没有核实（无记录），所以没有放进正式名单。

---

## 二、汇总对比表

| # | 论文（首位作者，年份） | 任务 | 深度学习/非深度学习 | 外部验证方式 | 主指标 |
|---|---|---|---|---|---|
| 1 | Zheng 2021 | RVOT/LVOT | 非深度学习（XGBoost + 形态特征） | 无，患者级随机划分 | ACC、AUC、SE、SP，带 95%CI |
| 2 | Zheng 2022 | 21 位点起源 | 非深度学习（Extra Trees） | 无，患者级划分 | ACC、F1 |
| 3 | Wang 2023 | 11 区起源 | 非深度学习（两步分类 + 手工特征） | 无记录 | ACC、rank accuracy |
| 4 | Doste 2022 | 流出道起源 | 仿真数据 + 机器学习 | 两家外院 | ACC |
| 5 | Nakasone 2022 | RVOT/LVOT | 深度学习（CNN + Grad-CAM） | 无 | ACC、Recall |
| 6 | Gyawali 2022 | 激动起源定位 | 深度学习（解耦 VAE） | 无，患者级划分 | ACC、AUC |
| 7 | Lampert 2023 | PVC → 心肌病 | 深度学习 + Cox | 同系统 4 家外院 | AUROC、AUPRC、亚组 |
| 8 | Cai 2022 | PVC 心搏检测 | 混合（专家规则 + 模板） | 跨库（INCART、CPSC2020 隐藏集） | Se、P+、ACC |
| 9 | Reyna 2022 | 多标签分类 | 多种 | 隐藏跨来源测试 | 挑战赛得分 |
| 10 | Leinonen 2024 | 验证方法学 | 多种 | 留一来源 CV | 估计偏差 |
| 11 | Ballas 2023 | 域泛化基准 | 深度学习 + DG 算法 | 留一域 | 准确率（无记录） |
| 12 | Kiyasseh 2021 | 自监督预训练 | 深度学习 | 无 | AUC 等 |
| 13 | Bender 2024 | 可解释性 | 深度学习 + 归因 | 不适用 | 定性 |
| 14 | Sau 2024 | 风险数字标志物 | 深度学习 + 生存模型 | 跨国 5 队列 | C-index |
| 15 | Lai 2023 | 60 类诊断 | 深度学习（自监督） | 在线 2 个月 + CPSC2018 | AUROC、F1、SE、SP |

一个直接的观察：PVC 起源定位的论文多数只有内部验证，报告的准确率在 90% 以上（#1、2、5）。少数做了外部验证的（#4），准确率在 0.76–0.86 之间。这和我们遇到的「本地涨、外部不涨」是同一个现象。这是基于文献的归纳，没有做正式的荟萃分析。

---

## 三、这些论文怎么组织

1. **研究问题**：
   - 临床决策型：消融前预测起源位点（#1–5）。
   - 风险分层型：PVC 患者会不会发生心肌病（#7）、死亡风险（#14）。
   - 检测型：心搏级 PVC 识别（#8）。
   - 数字标志物论文通常要回答三个问题：标志物能不能测出来（检测），能不能泛化（外部验证），有没有增量价值（相对传统指标或 PVC 负荷）。
2. **数据**：
   - 金标准标签要讲清楚：起源位点用「消融成功位点」，结局用 LVEF 或死亡。
   - 患者级划分要明确写出（#2、#6、#7）。
   - 公开库常拿来做预训练或外部对照，例如 Zheng 334 例、PTB-XL、CPSC。
3. **外部验证设计**：好论文至少有一个独立来源的测试集（#4、#7、#14），并按性别、种族等亚组报告（#7）。
4. **主指标**：
   - 分类任务：AUROC 加 AUPRC，或 ACC、SE、SP，带 95%CI。
   - 风险任务：C-index。
   - 心搏检测：Se、P+。
   - 更规范的论文还会和传统算法或临床判据做头对头比较（#5、#7、#14）。
5. **可解释性**：
   - 深度学习论文用 Grad-CAM、IG、LRP 归因，并和已知电生理判据对照（#5、#13）。
   - 非深度学习论文用 SHAP 或特征排序（#1、#4）。
   - 要说清楚，归因只是模型解释，不等于机制。#14 用 GWAS/PheWAS 增加生物学合理性，也只到统计关联这一层。

## 四、常见外部验证做法

| 做法 | 例子 | 优点 | 局限 |
|---|---|---|---|
| 留一中心/来源（leave-one-site/source-out） | #9 隐藏测试库、#10、#11 | 最贴近「换一家医院」，偏差接近 0（#10） | 方差大，来源少时置信区间宽 |
| 同一医疗系统内的多院区 | #7 | 容易实施，能做亚组 | 设备和标注习惯可能相近，外部性偏弱 |
| 跨国、跨人群 | #14 | 说服力最强 | 需要合作数据 |
| 跨数据库（公开库之间） | #8 MIT-BIH → INCART，#4 | 成本低 | 公开库和真实临床差异仍然存在 |
| 时间外推（temporal validation） | 本次 15 篇中没有明确实例（无记录）；TRIPOD+AI 认可这种做法 | 能检测时间漂移 | 同院同设备，外部性有限 |
| 前瞻/在线部署 | #15 | 最接近真实使用 | 成本高，要伦理和工程投入 |

## 五、审稿关注点（结合 TRIPOD+AI 2024 和 CLAIM 2024）

1. **数据泄漏（data leakage）**：同一患者的多条 ECG 或多个心搏是否跨了训练集和测试集。#2、#6、#7 都明确写了患者级划分；起源定位类论文常见单人多条记录（#2 一共 18,612 条记录、545 人）。
2. **划分方式**：K-fold 或随机划分会高估模型在新医院的表现（#10）。审稿人会要求按来源留出。
3. **类别不平衡和患病率**：RVOT 约占 77%（Zheng 334 例数据集）。AP/AUPRC 的数值随阳性率变化，不同医院的 PVC 阳性率不同，AP 不能直接横比，需要同时报告各站点的阳性率和 AUROC。这一条是统计学常识，本次没有找到专门的 PVC 文献。
4. **校准（calibration）和阈值**：阈值要在验证集上定好再锁定（#1 的做法）。外部集要报告校准曲线或校准斜率；如果在目标站点重新校准，必须单独说明。
5. **亚组**：性别、年龄、种族、设备（#7 按性别和种族分层）。
6. **标签异质性**：各库标注来源不同，有的是机器判读，有的是单人或多人判读（#9）。审稿人会问 PVC 标签是记录级还是心搏级，谁标的。
7. **和临床基线比**：传统 ECG 判据、PVC 负荷（#5、#7）。
8. **可复现**：代码、模型、数据可得性（#9 要求提交可运行代码）。
9. **报告规范**：预测模型按 TRIPOD+AI 写，影像类按 CLAIM 2024。ECG 不是影像，一般以 TRIPOD+AI 为主。

---

## 六、我们可以怎么借鉴（针对「本地 AP 涨、外部不涨」，按优先级排序）

**1. 先把评估做对：留一来源验证、患者级划分、分站点报告阳性率和校准（最优先）**
- 解决什么：判断「本地涨」是真进步，还是随机划分或 K-fold 的乐观估计（#10 的实验结果），或者是不同站点 PVC 阳性率不同造成的 AP 假象。
- 最小实验：用现有模型在公开库和绍兴、宁波之间做留一来源（leave-one-source-out）矩阵。每格同时报告 AUROC、AP、该站点 PVC 阳性率和校准斜率。对照现在的随机划分结果，同时写出绝对差和相对差。
- 成本：低。不需要新模型，只是重跑划分和评估，约 1–3 天。

**2. 诊断模型是否在学「来源捷径」，并统一预处理和标签**
- 解决什么：#10 显示 ECG 能以约 0.97 的准确率识别数据来源；#9 列出的跨库差异来源包括滤波、厂商预处理、标注习惯。如果我们的 PVC 模型同时学到了「哪家医院」，外部就不会涨。
- 最小实验：
  - (a) 冻结现有模型的表征，训练一个线性探针（linear probe）预测数据来源，看准确率。
  - (b) 统一采样率、带通滤波、幅值单位（mV）、导联顺序，把 PVC 标签统一到同一定义（记录级还是心搏级，SNOMED 编码）。
  - (c) 统一之后重复第 1 条的矩阵。
- 成本：低到中，约 1 周。「来源捷径是外部不涨的原因」目前是【机制假说】，要靠这个实验来检验。

**3. 加一条可解释的特征工程基线，用节律和形态特征做数字标志物（非深度学习）**
- 解决什么：生理定义清楚的特征可能比端到端深度学习更不容易受来源影响，这是【机制假说】。依据是：#8 的模板加节律规则跨库表现稳定；#1–3 的特征加树模型在内部表现很好；#4 指出手工判据换库会掉分，所以特征也要做外部检验。
- 最小实验：心搏级提取以下特征，用逻辑回归和 LightGBM/XGBoost，按第 1 条的留一来源协议，和现有深度学习模型直接比较外部 AUROC 和 AP，并用 SHAP 对照临床判据：
  - QRS 时限
  - 提前指数（coupling interval / 前一 RR）
  - 代偿间歇
  - 与本人主导模板的相关系数、面积差
  - T 波极性
  - 各导联主波方向
  
  再加一个混合模型：特征和深度学习表征拼接。
- 成本：中，约 1–2 周。好处是可以直接写成数字标志物论文的主线：可解释、可测量、可外部验证。

**4. 换上 CS 域泛化方法，但要用严格的模型选择和强 ERM 基线**
- 解决什么：直接针对跨队列泛化。
- 最小实验：接入 BioDG 代码（#11），在「公开库多源 → 留出绍兴或宁波」上比较以下方法：
  - ERM 加强数据增强
  - GroupDRO / IRM / Deep CORAL / MMD（DomainBed 系列）
  
  模型选择只用训练域的留一域验证，不能看目标医院（Gulrajani 2021）。每个方法跑 3 个随机种子。如果 DG 方法相对 ERM 的提升小于种子间波动，就不升级。
- 成本：中，约 2 周，需要 GPU。注意：Gulrajani 2021 的实验结果显示，严格选择下 ERM 往往不输 DG 方法，所以预期提升可能有限。

**5. 用目标医院的无标签 ECG 做自监督预训练，必要时少量标注微调**
- 解决什么：让表征适应绍兴和宁波的设备和人群分布，又不依赖它们的标签。依据是 #12 CLOCS 的患者级对比学习，以及 #15 用 49 万份无标签 ECG 做自监督预训练。
- 最小实验：在公开库加目标医院的无标签 ECG 上做 CLOCS 式预训练，然后在公开库上微调。外部测试对比「有、没有目标域无标签预训练」两种情况。可选：再画一条目标域少量标签（例如 50、100、200 例）的学习曲线。
- 成本：中到高，约 2–4 周，需要 GPU 和数据合规审批。

建议顺序：先做第 1、2 条，一共约 2 周，就能判断外部不涨的根因。根因不同，后面的方案也不同：如果是阳性率或标签问题，先修数据和指标；如果是来源捷径，就做第 3–5 条。论文写作按 TRIPOD+AI 组织，可以参照 #7 和 #14 的结构：开发、留一来源外部验证、亚组、校准、和传统判据及 PVC 负荷比较、可解释性对照临床判据。

---

### 说明与局限
- 15 篇的 DOI 都经过 Crossref 或 OpenAlex 核对。#8、#9 的出版社页面拒绝脚本访问，已改从 PMC 打开确认。IEEE 和 BMJ 等页面返回防爬状态码，但 Crossref 元数据完整。
- 本次没有找到 2021–2026 年在 Nature Medicine、Eur Heart J 或 Heart Rhythm 发表、并做了外部验证的 PVC 专门研究（不代表一定没有，只是本次检索没有命中）。
- 文中没有核对的具体数值都写了「无记录」。
