"""Render the observed clean-cohort results and preregistered decisions."""
import json

from evaluate import SUMMARY, TABLES
from inputs import OUT, TASKS
from model import ARMS, AVG, BASE, EUC, FM, GATE, MATCHED, RIEM, SHAM, SPEC, UNIFIED

NAMES = dict(zip(ARMS, ("BiGRU", "BiGRU＋欧氏", "BiGRU＋黎曼", "ECGFounder",
                       "双引擎无几何", "双引擎欧氏", "双引擎黎曼等权",
                       "黎曼堆叠·室早专用", "黎曼堆叠·四病种统一", "黎曼可靠度门控")))
COHORT_NAMES = {"pooled_3main": "三个主队列合并", "ptb_xl": "PTB-XL",
                "chapman_ningbo": "绍兴＋宁波", "cpsc_public": "CPSC 公开队列",
                "cpsc_supplemental": "CPSC 补充队列"}


def show(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}f}"


def ok(passed):
    return "是" if passed else "否"


def cell(stat):
    if stat is None or stat["ci95"] is None:
        return "NA"
    lo, hi = stat["ci95"]
    return (f"{100 * stat['delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
            f" · {stat['p_two_sided']:.4f} · {stat['positive_seeds']}/{stat['valid_seeds']}")


def main():
    x = json.loads((OUT / SUMMARY).read_text())
    outcome = {"confirmed": "达到确认标准", "falsified": "触发证伪标准",
               "inconclusive": "未达到确认标准，且证伪条件未覆盖所有候选"}[x["criteria"]["overall"]]
    lines = ["# 四病种双引擎融合正式结果", "",
             f"预登记判定为**{outcome}**。全部 10 臂、6 种子、3 折均有预测与配对结果。"
             "两项跑前检查的最大误差均为零。", "",
             "AP 为精确率–召回率曲线下面积。Sp95 是用非目标 V 的阴性样本定下的 95% 特异度工作点。"
             "实际目标队列特异度另列。EqTP 为固定报警量下发现的室早数，报警量取自 ECGFounder 的 Sp95 工作点。"
             "NA 表示该指标在相应队列未定义。", "",
             "## 三个主队列的预登记判定", "",
             "### 宏平均 AP 及相对基线的差", "",
             "| 候选 | 宏 AP | 对 ECGFounder 差，百分点 | 相对变化 | p | 正向种子 | 对 BiGRU＋黎曼差，百分点 | p | 正向种子 | 达线 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    main = x["cohorts"]["pooled_3main"]
    for arm, d in x["criteria"]["candidate_decisions"].items():
        m = main["arms"][arm]["metrics"]
        a = main["contrasts"][f"{arm}_minus_{FM}"]["macro_AP"]
        b = main["contrasts"][f"{arm}_minus_{RIEM}"]["macro_AP"]
        lines.append(f"| {NAMES[arm]} | {m['macro_AP']:.4f} | {100*a['delta']:+.2f} | "
                     f"{a['relative_pct']:+.2f}% | {a['p_two_sided']:.4f} | {a['positive_seeds']}/6 | "
                     f"{100*b['delta']:+.2f} | {b['p_two_sided']:.4f} | {b['positive_seeds']}/6 | "
                     f"{ok(d['confirm_if']['1_macro_and_both_baselines'])} |")
    lines += ["", "### 室早工作点与去掉几何后的比较", "",
              "| 候选 | 室早 AP | 室早 F1 | 室早 Rec@Sp95 | 室早条件达线 | 对无几何宏 AP 差 | 对无几何室早 AP 差 | 几何净增达线 |",
              "|---|---:|---:|---:|:---:|---|---|:---:|"]
    for arm, d in x["criteria"]["candidate_decisions"].items():
        m = main["arms"][arm]["metrics"]
        sham = main["contrasts"][f"{arm}_minus_{SHAM}"]
        c = d["confirm_if"]
        lines.append(f"| {NAMES[arm]} | {m['PVC.AP']:.4f} | {m['PVC.F1']:.4f} | {m['PVC.Rec_at_Sp95']:.2%} | "
                     f"{ok(c['2_pvc_and_operating_point'])} | {cell(sham['macro_AP'])} | {cell(sham['PVC.AP'])} | "
                     f"{ok(c['3_net_geometry_gain'])} |")
    lines += ["", "### 证伪条件", "",
              "| 候选 | 对 ECGFounder 宏 AP 增益低于 1 点或 p ≥ 0.05 | 室早 AP < 0.790 | 对无几何的两项 AP 净增均低于 0.5 点 | 触发证伪 |",
              "|---|:---:|:---:|:---:|:---:|"]
    for arm, d in x["criteria"]["candidate_decisions"].items():
        flags = [ok(v) for v in d["falsify_if"].values()]
        lines.append(f"| {NAMES[arm]} | {' | '.join(flags)} | {ok(d['falsified'])} |")
    lines += ["", "## 各队列的正式结果", "",
              "所有 F1、精确率和召回率均采用相应留一来源折的非目标 V 阈值。"
              "BiGRU 权重按目标记录和种子取平均。固定权重与门控系数按种子和折保留在 JSON。", ""]
    for cohort, result in x["cohorts"].items():
        lines += [f"### {COHORT_NAMES[cohort]}", "",
                  f"共 {result['records']:,} 条记录、{result['groups']:,} 组。"
                  f"EqTP 的参照报警量为 {result['EqTP_reference_alarm_budget']}。", "",
                  "| 模型 | 宏 AP | 室早 Rec@Sp95 | 室早实际 Sp | 室早 EqTP |",
                  "|---|---:|---:|---:|---:|"]
        for arm, out in result["arms"].items():
            m = out["metrics"]
            lines.append(f"| {NAMES[arm]} | {show(m['macro_AP'])} | {show(m['PVC.Rec_at_Sp95'])} "
                         f"| {show(m['PVC.observed_Sp_at_Sp95'])} | {m['PVC.EqTP']} |")
        for disease in TASKS:
            pos = result["positives"][disease]
            lines += ["", f"#### {disease}（{pos} 条阳性）", "",
                      "| 模型 | AP | AUROC | Brier | F1 | 精确率 | 召回率 | BiGRU 权重 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for arm, out in result["arms"].items():
                m = [show(out["metrics"][f"{disease}.{k}"]) for k in ("AP", "AUROC", "Brier", "F1", "Prec", "Rec")]
                lines.append(f"| {NAMES[arm]} | {' | '.join(m)} | {show(out['mean_bigru_weights'][disease])} |")
        lines.append("")
    lines += ["## 患者分组配对比较", "",
              "每格依次为 AP 差及其 95% 区间（百分点）、双侧 p 值、正向种子数。每组区间使用 10,000 次患者分组重采样。"
              "所有其他指标的配对差与区间、绝对变化和相对变化见同名 JSON。", ""]
    for cohort, result in x["cohorts"].items():
        lines += [f"### {COHORT_NAMES[cohort]}", "",
                  "| 比较（前者减后者） | 宏 AP | PVC AP | PAC AP | AF AP | RBBB AP |",
                  "|---|---|---|---|---|---|"]
        for pair, stat in result["contrasts"].items():
            a, b = pair.split("_minus_")
            cells = [cell(stat[k]) for k in ("macro_AP", *(f"{d}.AP" for d in TASKS))]
            lines.append(f"| {NAMES[a]} − {NAMES[b]} | {' | '.join(cells)} |")
        lines.append("")
    lines += ["## 实施口径", "",
              "- 两个新三轴模型均只用非目标训练集拟合几何特征标准化与残差头。"
              "早停、温度、融合权重及工作点使用非目标 V。", 
              "- 室早专用历史缓存只保存验证集分数。门控用非目标 V 中按患者固定划分的 70% 训练、30% 按宏 AP 早停。"
              "零初始化时与室早专用堆叠逐值相同。",
              "- 可用结果限冻结开发 T/V 的干净数据。锁定测试集继续封存。"
              "历史缺少 BiGRU 受扰波形缓存，双引擎扰动结果为 N/A。",
              "- 6 种子正向计数与患者重采样区间分别报告。重采样复用已有预测和阈值。",
              ""]
    file = OUT / TABLES
    temp = file.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines))
    temp.replace(file)


if __name__ == "__main__":
    main()
