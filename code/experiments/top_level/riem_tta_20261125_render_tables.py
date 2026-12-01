"""Render the frozen batch's aggregate JSON as readable results tables."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "summary_20261125_riem_tta_3axis_4disease_6seed.json"
OUT = ROOT / "tables_20261125_riem_tta_3axis_4disease_6seed.md"
DISEASES = ("PVC", "PAC", "AF", "RBBB")
CONDITIONS = {"clean": "干净", "gain": "逐导联增益", "global_mix": "医院级固定混合",
              "local_mix": "逐记录随机混合"}
NAMES = {
    "3Axis_Euc_Raw": "三轴欧氏原始",
    "3Axis_Euc_Align": "三轴欧氏对齐",
    "3Axis_Riem_Raw": "三轴黎曼原始",
    "3Axis_Riem_Recenter": "三轴黎曼仅重定心",
    "3Axis_Riem_SPDAlign": "三轴黎曼 SPDAlign",
    "bigru_mt4_s1": "冻结 BiGRU-MT4",
    "bigru_mt4_s2_global_only": "BiGRU-MT4 + 无几何头",
    "bigru_mt4_plus_3axis_euc_align": "BiGRU-MT4 + 三轴欧氏对齐",
    "bigru_mt4_plus_3axis_riem_spdalign": "BiGRU-MT4 + 三轴黎曼 SPDAlign",
}


def number(value):
    return "—" if value is None else f"{value:.4f}"


def contrast(value, with_seeds=False):
    low, high = value["ci95"]
    txt = (f'{value["delta_pp"]:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}], '
           f'p={value["p_two_sided"]:.4f}')
    if value["relative_pct"] is not None:
        txt += f', 相对 {value["relative_pct"]:+.1f}%'
    if with_seeds:
        txt += f', {value["positive_seeds"]}/6'
    return txt


def compared(matrix, left, right):
    return matrix[f"{left} vs {right}"]


def make_table(columns, rows):
    return ["| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def decision_table(a, b):
    first = "3Axis_Riem_SPDAlign"
    second = "bigru_mt4_plus_3axis_riem_spdalign"
    a_clean = a["pairwise_pooled_3main"]["clean"]
    a_stress = a["pairwise_pooled_3main"]["global_mix"]
    b_clean = b["pairwise_pooled_3main"]["clean"]
    b_stress = b["pairwise_pooled_3main"]["global_mix"]
    rows = []
    def add(label, c, endpoint, minimum, pmax, seeds=False):
        v = c["macro_ap"] if endpoint == "macro_ap" else c[endpoint]["ap"]
        passed = (v["delta_pp"] >= minimum and v["p_two_sided"] < pmax
                  and (not seeds or v["positive_seeds"] == 6))
        rows.append((label, contrast(v, seeds), "通过" if passed else "未通过"))
    add("干净宏 AP 对欧氏对齐 ≥ +2 pp，p < 0.01",
        compared(a_clean, first, "3Axis_Euc_Align"), "macro_ap", 2, 0.01)
    add("干净 RBBB 对欧氏对齐 ≥ +15 pp，p < 0.001",
        compared(a_clean, first, "3Axis_Euc_Align"), "RBBB", 15, 0.001)
    for comparator in ("3Axis_Euc_Align", "3Axis_Riem_Raw"):
        for endpoint in ("macro_ap", "RBBB"):
            title = "宏 AP" if endpoint == "macro_ap" else "RBBB"
            add(f"固定混合 {title} 对{NAMES[comparator]} ≥ +10 pp，p < 0.001",
                compared(a_stress, first, comparator), endpoint, 10, 0.001)
    add("干净融合宏 AP 对冻结 BiGRU-MT4 ≥ +3 pp，p < 0.01，6/6",
        compared(b_clean, second, "bigru_mt4_s1"), "macro_ap", 3, 0.01, True)
    add("干净融合宏 AP 对无几何头 ≥ +2 pp，p < 0.05，6/6",
        compared(b_clean, second, "bigru_mt4_s2_global_only"), "macro_ap", 2, 0.05, True)
    for heading, matrix in (("干净", b_clean), ("固定混合", b_stress)):
        v = compared(matrix, second, "bigru_mt4_plus_3axis_euc_align")["macro_ap"]
        judgment = ("点估计为正，区间跨零" if v["ci95"][0] <= 0 < v["delta"]
                    else "点估计为正" if v["delta"] > 0 else "未通过")
        if heading == "固定混合":
            judgment = "通过" if v["delta"] > 0 and v["p_two_sided"] < .05 else "未通过"
        rows.append((f"{heading}融合宏 AP 对同构欧氏", contrast(v, True), judgment))
    pvc = b["tables"]["clean"][second]["pooled_3main"]["PVC"]["ap"]
    rows.append(("干净融合 PVC AP ≥ 0.795", number(pvc), "通过" if pvc >= .795 else "未通过"))
    for condition, matrix, threshold in (("干净", a_clean, -1.), ("固定混合", a_stress, 3.)):
        comp = compared(matrix, first, "3Axis_Riem_Raw")
        for endpoint in ("macro_ap", "RBBB"):
            value = comp["macro_ap"] if endpoint == "macro_ap" else comp[endpoint]["ap"]
            title = "宏 AP" if endpoint == "macro_ap" else endpoint
            rows.append((f"证伪检查 · {condition} {title} 相对黎曼原始 < {threshold:+.0f} pp",
                         contrast(value), "触发" if value["delta_pp"] < threshold else "未触发"))
    return make_table(("预登记条件", "实际结果", "判定"), rows)


def all_point_tables(part, cohort):
    is_a = part == "A"
    results = data[f"part_{part.lower()}"]["tables"]
    rows = []
    for cond, arms in results.items():
        for arm, result in arms.items():
            d = result[cohort]
            scores = (("ap",) if is_a else ("ap", "f1", "recall"))
            rows.append((CONDITIONS[cond], NAMES[arm],
                         *("/".join(number(d[key][score]) for score in scores) for key in DISEASES),
                         number(d["macro_ap"])))
    return make_table(("场景", "模型", *DISEASES, "宏 AP"), rows)


def pairwise(part, field):
    result = data[f"part_{part.lower()}"][field]
    rows = []
    for cond, comparisons in result.items():
        for name, d in comparisons.items():
            pair = " 对比 ".join(NAMES[n] for n in name.split(" vs "))
            rows.append((CONDITIONS[cond], pair,
                         *(contrast(d[disease]["ap"]) for disease in DISEASES),
                         contrast(d["macro_ap"], part == "B")))
    return make_table(("场景", "比较", *DISEASES, "宏 AP"), rows)


def threshold_contrasts():
    rows = []
    for cond, comparisons in data["part_b"]["pairwise_pooled_3main"].items():
        for name, d in comparisons.items():
            pair = " 对比 ".join(NAMES[n] for n in name.split(" vs "))
            for metric in ("f1", "recall"):
                rows.append((CONDITIONS[cond], pair, metric,
                             *(contrast(d[disease][metric]) for disease in DISEASES)))
    return make_table(("场景", "比较", "指标", *DISEASES), rows)


def seed_tables():
    rows = []
    for cond, arms in data["part_b"]["tables"].items():
        for arm, stats in arms.items():
            for seed, scores in stats["per_seed_pooled_3main"].items():
                rows.append((CONDITIONS[cond], NAMES[arm], seed,
                             *("/".join(number(scores[disease][m]) for m in ("ap", "f1", "recall"))
                               for disease in DISEASES), number(scores["macro_ap"])))
    return make_table(("场景", "模型", "种子", *DISEASES, "宏 AP"), rows)


if __name__ == "__main__":
    data = json.loads(SOURCE.read_text())
    assert data["status"] == "ALL_DONE_EXIT_0"
    a, b = data["part_a"], data["part_b"]
    main = a["tables"]["clean"]["3Axis_Euc_Raw"]["pooled_3main"]
    out = [
        "# 四病种三轴黎曼心脏指纹与跨中心对齐结果", "",
        "批次 `20261125-riem-tta-3axis-4disease-6seed`。"
        f'主汇总含 {main["records"]:,} 条留院验证记录、{main["groups"]:,} 个冻结分组。'
        "四病种平均精确率取各病种 AP 的算术平均。Part B 的主表使用每条记录六种子的平均概率。",
        "",
        "在非目标中心的训练集 T 拟合模型。只用非目标中心验证集 V 选参数、早停、校准和定阈值。"
        "留出中心 V 的波形与质量信息可用于无监督对齐，其疾病标签仅用于评分。"
        "置信区间来自 10,000 次配对分组重抽样，分组沿用冻结开发集。CPSC 使用恢复文件的 SHA 分组，"
        "其跨记录患者身份无法由这一分组证明。重抽样固定已拟合模型与对齐参数。", "",
        "合成矩阵审计的最大误差为 "
        f'{max(r["max_error"] for r in data["audit"]["runs"]):.3e}，'
        "Stage 2 重复运行的最大误差为 "
        f'{data["audit"]["stage2_determinism_max_error"]:.3e}。'
        "波形混合会改变 R 峰检测、分段及相关矩阵归一化。合成矩阵同余变换的精度与实际波形扰动的预测表现分别判读。", "",
        "SQI 采用至少 4 个有效 QRS 和 ST-T 窗口、QRS 矩阵条件数低于 100、基线残差范数比低于 0.75。"
        "通过门槛后按基线残差比连续降权。切空间在 8×8 矩阵上完成旋转后提取严格上三角的 28 个元素，"
        "欧氏对照用同样数量的元素，按域白化并通过三阶矩统一特征方向。"
        "压力测试重做三轴特征与 R 峰检测。Part B 固定干净波形的 BiGRU 输出，仅扰动几何输入。"
        "Stage 2 保留零初始化残差头作为第 0 轮，选中时输出等于原始冻结分数。", "",
        "## 预登记判定", "", *decision_table(a, b),
        "## Part A 纯几何主表", "", *all_point_tables("A", "pooled_3main"),
        "## Part B 六种子融合主表", "",
        "每病种单元格依次为 AP / F1 / 召回率。F1 和召回率使用非目标 V 选出的 F1 最优阈值。", "",
        *all_point_tables("B", "pooled_3main"),
        "## 配对区间与双侧 p 值", "",
        "每格依次为绝对变化（百分点）、95% 区间、双侧 p 值和相对变化百分比。Part B 宏 AP 加列正向种子数。", "",
        "### Part A 各场景臂间 AP 差", "", *pairwise("A", "pairwise_pooled_3main"),
        "### Part A 各臂压力测试相对干净的 AP 变化", "", *pairwise("A", "stress_change_from_clean_pooled_3main"),
        "### Part B 各场景臂间 AP 差", "", *pairwise("B", "pairwise_pooled_3main"),
        "### Part B 各臂压力测试相对干净的 AP 变化", "", *pairwise("B", "stress_change_from_clean_pooled_3main"),
        "### Part B 阈值指标比较", "", *threshold_contrasts(),
        "## Part B 逐种子主汇总", "", *seed_tables(),
    ]
    for cohort, heading in (("all_dev_v", "开发 V 全部"), ("ptb_xl", "PTB-XL"),
                            ("chapman_ningbo", "绍兴与宁波"), ("cpsc_public", "CPSC 公开批"),
                            ("cpsc_supplemental", "CPSC 补充批")):
        out.extend([f"## {heading}", "", "### Part A", "", *all_point_tables("A", cohort),
                    "### Part B", "", *all_point_tables("B", cohort)])
    OUT.write_text("\n".join(out))
    print(OUT)
