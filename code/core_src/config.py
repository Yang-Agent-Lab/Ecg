"""全局配置：路径、类别与 SNOMED CT 映射、预处理常量。

所有数据均来自 PhysioNet/CinC Challenge 2021 训练集（v1.0.3），四个源统一使用
WFDB 头文件中的 SNOMED CT 诊断码，避免 PTB-XL 的 SCP 编码与其他源不一致。
"""
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # 下载的 challenge-2021/1.0.3/training 放这里
PROC_DIR = ROOT / "data" / "processed"     # 预处理后的 memmap / npz
RESULT_DIR = ROOT / "models" / "outputs"
FIG_DIR = ROOT / "reports" / "figures"

# 可选：PTB-XL 官方 ptbxl_database.csv，用于把 HRxxxxx 记录映射到患者 ID
PTBXL_DB_CSV = RAW_DIR / "ptbxl_database.csv"

# ---------------------------------------------------------------- 数据源
# 键 = 论文中的源名称；值 = challenge-2021 training 下的子目录
SOURCES = {
    "PTB-XL": ["ptb-xl"],
    "Chapman-Ningbo": ["chapman_shaoxing", "ningbo"],
    "Georgia": ["georgia"],
    "CPSC": ["cpsc_2018", "cpsc_2018_extra"],
}
SOURCE_NAMES = list(SOURCES.keys())

# ---------------------------------------------------------------- 导联
LEADS_12 = ["I", "II", "III", "aVR", "aVL", "aVF",
            "V1", "V2", "V3", "V4", "V5", "V6"]
# III、aVR、aVL、aVF 是 I、II 的线性组合 → 只有 8 个独立导联
INDEP_LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEP_IDX = [LEADS_12.index(l) for l in INDEP_LEADS]

# ---------------------------------------------------------------- 信号
FS = 100            # 目标采样率 (Hz)
DURATION_S = 10
T = FS * DURATION_S  # 1000
HP_CUTOFF = 0.5      # 高通截止 (Hz)，去基线漂移

# R 波锚定的波段窗口（单位：采样点 @100Hz，相对 R 峰）
# 近似：P ≈ [-200,-80) ms，QRS ≈ [-50,+70) ms，ST-T ≈ [+70,+400) ms
BAND_WINDOWS = {
    "P": (-20, -8),
    "QRS": (-5, 7),
    "STT": (7, 40),
}

# ---------------------------------------------------------------- 类别
# 11 类。SNOMED CT 码按 PhysioNet/CinC Challenge 2021 官方 dx_mapping_scored.csv 与
# dx_mapping_unscored.csv 核对（2026-10-30）；Challenge 视为等价的码已合并。
# 超类归属参照 PTB-XL 的诊断超类：缺血归 STTC，室内传导/分支阻滞归 CD，电压标准归 HYP。
# 注意：NORM 指“窦性心律”（426783006），不等于“无任何异常”，论文中需如实说明。
CLASS_SNOMED = {
    "1AVB": ["270492004"],
    "AF":   ["164889003"],
    "CD":   ["698252002",   # 非特异性室内传导阻滞 NSIVCB
             "445118002",   # 左前分支阻滞 LAnFB
             "445211001",   # 左后分支阻滞 LPFB
             "713426002",   # 不完全性右束支阻滞 IRBBB
             "251120003",   # 不完全性左束支阻滞 ILBBB
             "6374002",     # 束支阻滞（未分型）BBB
             "82226007"],   # 弥漫性室内阻滞
    "HYP":  ["164873001",   # 左室肥厚 LVH
             "55827005",    # 左室高电压 LVHV（Chapman/Ningbo 的主要编码）
             "89792004",    # 右室肥厚 RVH
             "266249003",   # 心室肥厚
             "67741000119109",  # 左房扩大 LAE
             "446813000",   # 左房肥大
             "253352002",   # 左房异常
             "446358003",   # 右房肥大
             "253339007",   # 右房异常
             "67751000119106",  # 右房高电压
             "195126007"],  # 心房肥大
    "LBBB": ["164909002", "733534002"],   # LBBB / 完全性 LBBB
    "MI":   ["164865005",   # 心肌梗死
             "164867002",   # 陈旧性心梗
             "54329005",    # 前壁心梗
             "57054005"],   # 急性心梗
    "NORM": ["426783006"],  # 窦性心律（Challenge 定义）
    "PAC":  ["284470004", "63593006",     # PAC / SVPB
             "251173003",   # 房性二联律
             "251170000"],  # 未下传房早
    "PVC":  ["427172004", "17338001",     # PVC / VPB
             "164884008",   # 室性异位搏动（CPSC 与 PTB-XL 的主要编码）
             "11157007",    # 室性二联律
             "251180001"],  # 室性三联律
    "RBBB": ["59118001", "713427006"],    # RBBB / 完全性 RBBB
    "STTC": ["164934002",   # T 波异常
             "59931005",    # T 波倒置
             "429622005",   # ST 段压低
             "164931005",   # ST 段抬高
             "164930006",   # ST 间期异常
             "428750005",   # 非特异性 ST-T 异常
             "55930002",    # ST-T 改变（Ningbo 的主要编码）
             "164861001",   # 心肌缺血
             "426434006",   # 前壁缺血
             "425419005",   # 下壁缺血
             "425623009",   # 侧壁缺血
             "413444003",   # 急性心肌缺血
             "413844008"],  # 慢性心肌缺血
}
CLASSES = list(CLASS_SNOMED.keys())
N_CLASSES = len(CLASSES)

# 某源某类阳性数 < 该阈值 → 视为“无可靠标注”，标签掩码置 0（训练和评估都排除）
MIN_POS_FOR_MASK = 20

# ---------------------------------------------------------------- 实验
SEEDS = [42, 52, 62]
VAL_FRAC = 0.15
ALIGN_VARIANTS = ["none", "train_rc", "test_rc", "test_rc_stretch"]
FEATURE_SETS = ["whole", "bands", "whole+bands"]
NOISE_SIGMAS_MV = [0.0, 0.05, 0.1, 0.2, 0.3]
MEAN_SUBSAMPLE = 5000   # 估计黎曼均值时每组最多抽多少个矩阵（速度）
