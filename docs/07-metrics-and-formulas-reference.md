# 评价指标、核心数学公式与统一符号参考手册

本手册整理了论文全文所需的**统一数学符号表、12 个核心公式（含可直接复制的 LaTeX 源码）与 7 类评价指标及统计口径**，确保各章节写作、公式编号和表格统计口径 100% 一致。

---

## 一、全文统一数学符号表（防章节符号冲突）

| 符号 | 含义 | 备注 |
|---|---|---|
| $X \in \mathbb{R}^{8 \times L}$ | 经 0.5 Hz 高通滤波的 8 独立导联心电信号 | 100 Hz，10 秒标准长度 $L=1000$ |
| $\mathcal{L}_8$ | 8 个线性独立导联集合 $\{\mathrm{I},\mathrm{II},\mathrm{V1}\text{--}\mathrm{V6}\}$ | 其余 4 肢体导联由 $\mathrm{I},\mathrm{II}$ 线性导出 |
| $t_k,\; M$ | 第 $k$ 个检测心搏峰值时刻与该记录有效心搏数 | 仅依赖无标签能量包络 |
| $Y_k \in \mathbb{R}^{8 \times 25}$ | 第 $k$ 搏去均值 QRS 局部时间窗 | $[-100, +150)\ \mathrm{ms}$；ST-T 窗 $[+100, +380)\ \mathrm{ms}$ |
| $C_k,\; C_{\mathrm{rec}},\; \widehat{C}_k$ | 单搏协方差、记录均值协方差与记录目标收缩协方差 | $\widehat{C}_k \in \mathcal{S}_{++}^8$（对称正定流形） |
| $d_{\mathrm{AIRM}}(\cdot,\cdot)$ | 仿射不变黎曼度量（AIRM）测地距离 | 满足严格 $GL(8)$ 同余不变性 |
| $W_{\mathrm{proj}} \in \mathbb{R}^{16 \times 8}$ | 双频带块对角协方差的固定正交低秩投影矩阵 | 仅在非目标训练集估计，$W_{\mathrm{proj}}^\top W_{\mathrm{proj}}=I_8$ |
| $Z_k$ | 经记录内留一参照 $R_{-k}$ 白化后的 $8\times 8$ SPD 矩阵 | 黎曼取 $\log(Z_k)$，同构欧氏对照取 $Z_k - I_8$ |
| $e \in \mathbb{R}^{25},\; \tilde{e}_c$ | 25 维逐搏局部事件特征及其标准化向量 | 保留搏位时相与节律同步耦合 |
| $p_{\mathrm{FM},c},\; p_{\mathrm{BiGRU},c}$ | 病种 $c$ 上基础模型分支与轻量几何分支的校准概率 | $c \in \{\text{PVC},\text{PAC},\text{AF},\text{RBBB}\}$ |
| $z_{0,c},\; p_{0,c}$ | 基础双分支融合对数几率与基础预测概率 | $p_{0,c} = \sigma(z_{0,c})$ |
| $g_c,\; B_c,\; T_c$ | 分歧与不确定度联合门控、平滑修正上界、温度缩放系数 | 全部仅在非目标来源上拟合 |
| $W = D(I_8 + c A)$ | 跨设备仿射扰动线性变换矩阵（与投影矩阵 $W_{\mathrm{proj}}$ 区分） | 满足 $\kappa(W)<20,\; |\det(W)|>10^{-2}$ |

---

## 二、12 个核心数学公式（附 LaTeX 源码与直觉解释）

### 1. 12 导联与 8 独立导联的线性重构关系
```latex
\mathrm{III} = \mathrm{II} - \mathrm{I}, \quad
\mathrm{aVR} = -\frac{\mathrm{I} + \mathrm{II}}{2}, \quad
\mathrm{aVL} = \mathrm{I} - \frac{\mathrm{II}}{2}, \quad
\mathrm{aVF} = \mathrm{II} - \frac{\mathrm{I}}{2}.
```
- **用途**：说明为何几何协方差取 8 个独立通道（避免 12 通道天然秩亏），以及 5 级扰动时如何先扰动 8 独立通道再无损重构为 12 导联输入深度网络。

### 2. 无标签 R 峰能量包络定位
- 对 0.5 Hz 零相移高通信号 $X$ 计算 8 通道一阶差分平方和，经 5 采样点（50 ms）滑动均值平滑得能量包络 $e[t]$；以阈值 $0.3 \times \mathrm{P98}(e)$、最小峰距 30 点（300 ms）检出候选峰，再于 $\pm 3$ 点内取 $\arg\max_t \sum_{i=1}^8 |X_i[t]|$ 精确定位 $\{t_k\}_{k=1}^M$。

### 3. 记录内目标收缩真实协方差（模块一抗扰动核心）
```latex
\widehat{C}_k = (1 - \alpha) C_k + \alpha C_{\mathrm{rec}}, \qquad
C_{\mathrm{rec}} = \frac{1}{M}\sum_{j=1}^{M} C_j, \qquad \alpha = 0.05.
```
- **用途**：用本条记录自身均值替代常规单位阵 $I$ 作为正则目标，避免 $W I W^\top \neq I$ 破坏同余等变性。退化保护仅在 $\lambda_{\min}(C_{\mathrm{rec}}) \le 10^{-10}\operatorname{tr}(C_{\mathrm{rec}})/8$ 时触发（开发集 7,112 条与锁定集 1,776 条均为 0 例退化）。

### 4. 仿射不变黎曼度量（AIRM）测地距离恒等式
```latex
d_{\mathrm{AIRM}}^2\bigl(\widehat{C}_i(WX),\, \widehat{C}_j(WX)\bigr)
= \sum_{l=1}^{8} \log^2 \lambda_l\!\left(\widehat{C}_i^{-1}\widehat{C}_j\right)
= d_{\mathrm{AIRM}}^2\bigl(\widehat{C}_i(X),\, \widehat{C}_j(X)\bigr).
```
- **直觉**：全记录承受任意可逆通道增益缩放与线性混合 $x \mapsto Wx+b$ 时，窗内去均值消去偏置 $b$，协方差按 $W\widehat{C}_k W^\top$ 变换，广义特征值 $\lambda_l$ 精确不变，距离零漂移。

### 5. 记录内无标签自参照偏离与白化切空间
```latex
s_k = \operatorname{median}_{j \neq k}\, d_{\mathrm{AIRM}}(\widehat{C}_k, \widehat{C}_j), \qquad
S_k = \log\!\left(M_{-k}^{-1/2} \widehat{C}_k M_{-k}^{-1/2}\right).
```
- **直觉**：用本记录内其余心搏作为参考原点（或留一 Karcher 均值 $M_{-k}$），自动抵消个体解剖差异，且任意起源异常搏均呈正向偏离。

### 6. 双频带块对角低秩降维与纯度量对照
```latex
P_k = W_{\mathrm{proj}}^\top \Sigma_k^{\mathrm{blk}} W_{\mathrm{proj}} + \varepsilon I_8, \qquad
Z_k = R_{-k}^{-1/2} P_k R_{-k}^{-1/2}.
```
- **说明**：对 8 通道分别施加 5–18 Hz 与 18–40 Hz 带通滤波构造 16×16 块对角矩阵 $\Sigma_k^{\mathrm{blk}}$（清零跨频带噪声块），经正交投影压缩至 8×8（中位条件数从 `27,567` 降至 `29.5`）；黎曼分支取 $\log(Z_k)$，严格同输入同投影的欧氏对照仅将 $\log(Z_k)$ 换为 $Z_k - I_8$。

### 7. 孤立转折回归比（区分偶发室早与持续传导阻滞）
```latex
\rho_k = \frac{d_k}{\tfrac{1}{2}(d_{k-1} + d_{k+1}) + \varepsilon}.
```
- **直觉**：偶发室早异常搏突跳后相邻搏立即恢复常态，$\rho_k \gg 1$；持续性右束支阻滞各搏均宽大畸形，$\rho_k \approx 1$。

### 8. 基础双分支对数几率融合
```latex
z_{0,c} = w_{c,1}\operatorname{logit}(p_{\mathrm{FM},c}) + w_{c,2}\operatorname{logit}(p_{\mathrm{BiGRU},c}) + b_c, \qquad
p_{0,c} = \sigma(z_{0,c}).
```

### 9. 分歧与不确定度联合门控（模块二核心）
```latex
g_c = \sigma\!\Bigl(\gamma_{c,0} + \gamma_{c,1}\bigl|p_{\mathrm{FM},c} - p_{\mathrm{BiGRU},c}\bigr| + \gamma_{c,2} \cdot 4 p_{0,c}(1 - p_{0,c})\Bigr).
```
- **直觉**：当两主干预测分歧大或基础概率接近 0.5 时，$g_c$ 增大；两者高置信度一致时，$g_c$ 趋小，保护强底座不引入额外方差。

### 10. 平滑有界局部残差修正与温度校准
```latex
\hat{p}_c = \sigma\!\left(\frac{z_{0,c} + g_c \cdot B_c \tanh\!\left(\dfrac{\beta_c^\top \tilde{e}_c}{B_c}\right)}{T_c}\right).
```
- **工程保障**：局部修正量严格有界于 $[-B_c, +B_c]$，光滑可微使优化器未收敛次数为 0；$\beta_c=\mathbf{0}$ 时精确退回基础双分支；模块三对房颤（AF）直接令局部修正项关闭。

### 11. 5 级跨设备仿射扰动模型
```latex
W = D(I_8 + c A), \qquad \kappa(W) < 20, \quad |\det(W)| > 10^{-2}.
```
- 5 档强度：Level 0（干净 $D=I_8, c=0$）、Level 1（$0.7\times\text{--}1.4\times, c=0.075$）、Level 2（$0.5\times\text{--}2.0\times, c=0.15$）、Level 3（$0.33\times\text{--}3.0\times, c=0.225$）、Level 4（$0.25\times\text{--}4.0\times, c=0.30$）。

### 12. 两条客观理论边界公式（高负荷反转与近奇异放大）
- **双模板 50% 自参照反转规律**：异常比例为 $p$、两模板测地距为 $D$ 时，归一化总体离散度为 $p(1-p)$（峰在 $p=0.5$），异常与正常到混合均值的平方残差差为 $(1-2p)D^2$（在 $p=0.5$ 过零反转）。
- **近奇异对数敏感度上界**：若 $A, B \succeq \epsilon I$，则 $\|\log A - \log B\|_F \le \|A - B\|_F / \epsilon$，解释了户外无取峰盲滑窗落在零方差等电位平段时的对数噪声放大现象。

---

## 三、评价指标与统计检验口径（防写混口径！）

1. **主指标：非插值平均精确率（AP / AUPRC）**
   - 临床队列中室早与房早阳性率仅约 5%–6%，AUROC 在高度不平衡下容易虚高，AP 更严格反映高分排序头部是否混入假阳性。
   - **四病种宏平均 AP（Macro AP）**：按每条记录的有效病种掩码分别计算 PVC、PAC、AF、RBBB 四个 AP 后取等权平均。
2. **辅助判别与概率校准指标**
   - **AUROC**：整体正负排序能力；
   - **Brier 分数**：$\frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$（越低越好），衡量预测概率的真实校准可靠度。
3. **临床工作点指标（严禁在目标医院或锁定集 E 重调阈值！）**
   - **`Rec@Sp95` / `F1@τ*_V` / `F1@Sp98`**：全部阈值均在非目标验证集 V 上锁定，用于模拟新医院零调参上线；锁定集 E 同步报实测特异度、召回率与 TP/FP/TN/FN 绝对例数。
   - **`EqTP`（等报警量检出数）**：强制各模型在目标医院发出完全相同数量的警报，直接比较抓到的真阳性病例数。
4. **跨设备数值不变性指标**
   - **相对 $L_2$ 漂移**：$\|\mathbf{d}_{\mathrm{pert}} - \mathbf{d}_{\mathrm{clean}}\|_2 / \|\mathbf{d}_{\mathrm{clean}}\|_2$（锁定集 E-8 门槛 $\le 10^{-8}$）。
5. **多随机种子汇总口径（严禁混淆！）**
   - **集成概率 AP（主表默认口径）**：先对 6 个种子（`101–106`）的校准概率逐记录求算术均值 $\bar{p}_c = \frac{1}{6}\sum_{s=1}^6 \hat{p}_c^{(s)}$，再计算 AP；
   - **6 种子均值 AP**：先分别算 6 个种子的 AP 再求均值（单独列明，不与前者混写）；
   - **逐种子一致性**：报告 6 个种子中候选方法优于对照的个数（如 `6/6`）。
6. **统计显著性检验口径**
   - 采用**来源内整患者组配对 Bootstrap 重采样 10,000 次**（所有对比共用固定抽样索引，抽样单位为 `source::patient_group`），报告点估计差值（单位：百分点 `pp`）、95% 百分位置信区间与双侧名义 $p$ 值（明确注明为 cluster bootstrap 名义双侧 $p$ 值，非置换检验）。
