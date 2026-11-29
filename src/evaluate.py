# -*- coding: utf-8 -*-
"""评测：全量机器判定指标 + 人工种子集核对 + 朴素基线对比。

两类指标的口径必须分开看：
    机器判定 —— 规则确定，任何人重跑都可复核，覆盖全量 20,000 条；
    人工核对 —— 只覆盖 gold/*_seed.csv 中的种子集，用于检验规则在边界上是否成立。

用法：
    py -3.13 src/evaluate.py
"""
import json
import os
from datetime import datetime

import pandas as pd

from audit_description import (TAG_RE, WS_RE, audit_one, load_descriptions,
                               strip_html)
from common import ROOT
from normalize_time import (ACTIONS, CAT_DAY_BOUNDARY, CAT_FUTURE_KNOWN,
                            CAT_FUTURE_UNKNOWN, CAT_INVERSION, CAT_YEAR,
                            DEFAULT_AS_OF, build_records, has_value, parse_time)

OUT_DIR = os.path.join(ROOT, "outputs")
GOLD_DIR = os.path.join(ROOT, "gold")

# 数据字典给出的两个基准值，用于核对识别召回
DICT_HTML = 4167
DICT_TRUNCATED = 6273

ENTITY_RE = r"&(?:[a-zA-Z]+|#\d+);"


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def eval_description_full():
    df = load_descriptions(None)
    raw = df["description"].fillna("")
    flags = pd.DataFrame([audit_one(t) for t in raw], index=df.index)
    clean = raw.map(strip_html)

    total = len(df)
    nonempty = raw.str.strip() != ""
    html_mask = flags["has_html"] | flags["has_escaped_html"]

    resid_tag = int(clean.str.contains(TAG_RE).sum())
    resid_esc = int(clean.str.contains(r"&lt;|&gt;|&#\d+;|&amp;").sum())
    resid_nl = int(clean.str.contains(r"[\r\n]").sum())
    empty_after = int(((clean.str.strip() == "") & nonempty).sum())
    idem_ok = int(clean.map(lambda c: strip_html(c) == c).sum())

    # 内容保全：清洗后长度 / 仅去标签后的长度，低于一半视为疑似过度删除。
    # 清洗后为空的不算过度删除——那 43 条原文只有 <para/> 或 &nbsp;。
    stripped_len = raw.map(
        lambda s: max(len(WS_RE.sub(" ", TAG_RE.sub(" ", s)).strip()), 1))
    length_ratio = clean.str.len() / stripped_len
    over_del = (length_ratio < 0.5) & nonempty & (clean.str.strip() != "")
    over_examples = df.loc[over_del, ["id"]].head(5)["id"].tolist()

    # 朴素基线：单条正则去标签，不还原实体、不折叠空白
    naive = raw.map(lambda s: TAG_RE.sub("", s or ""))
    baseline = {
        "原始标签残留条数": int(naive.str.contains(TAG_RE).sum()),
        "转义标签残留条数": int(naive.str.contains(r"&lt;|&gt;").sum()),
        "HTML实体残留条数": int(naive.str.contains(ENTITY_RE).sum()),
        "换行残留条数": int(naive.str.contains(r"[\r\n]").sum()),
    }

    truncated = int(flags["is_truncated"].sum())

    return {
        "总条数": total,
        "机器判定": {
            "空描述": int(flags["is_empty"].sum()),
            "含原始HTML": int(flags["has_html"].sum()),
            "含转义HTML": int(flags["has_escaped_html"].sum()),
            "含HTML去重合计": int(html_mask.sum()),
            "含换行": int(flags["has_newline"].sum()),
            "截断(>=1000字)": truncated,
            "至少一项缺陷": int(
                (html_mask | flags["has_newline"] | flags["is_truncated"]
                 | flags["is_empty"]).sum()),
        },
        "清洗后": {
            "原始标签残留条数": resid_tag,
            "HTML实体或转义残留条数": resid_esc,
            "换行残留条数": resid_nl,
            "原文仅含标记清洗后为空条数": empty_after,
            "幂等一致条数": idem_ok,
            "疑似过度删除条数(非空但长度不足一半)": int(over_del.sum()),
            "过度删除样例": over_examples,
        },
        "基线对照": baseline,
        "截断识别": {
            "识别条数": truncated,
            "数据字典值": DICT_TRUNCATED,
            "召回率": pct(min(truncated, DICT_TRUNCATED), DICT_TRUNCATED),
        },
        "HTML口径差异": {
            "本方案去重合计": int(html_mask.sum()),
            "数据字典值": DICT_HTML,
            "差值": int(html_mask.sum()) - DICT_HTML,
        },
    }


def eval_time_full():
    out, parsed, patterns, as_of = build_records(None, DEFAULT_AS_OF)
    total = len(out)
    counts = {k: int((out["category"] == k).sum()) for k in ACTIONS}

    inverted = sum(
        1 for r in parsed if r["start"] and r["end"] and r["start"] > r["end"])
    still_bad = int(((out["start_utc"] != "") & (out["end_utc"] != "")
                     & (out["start_utc"] > out["end_utc"])).sum())
    repaired = counts[CAT_INVERSION]
    degraded = int(out["reason"].str.contains("降级人工判定").sum())
    expected_residual = counts[CAT_DAY_BOUNDARY] + degraded

    # 解析成功率按「字段」统计，而不是按记录
    nonempty_fields = 0
    parse_fail = 0
    future_violation = 0
    for rec in parsed:
        for key in ("temporal_start", "temporal_end"):
            if has_value(rec[key]):
                nonempty_fields += 1
                parsed_dt = rec["start"] if key == "temporal_start" else rec["end"]
                if parsed_dt is None:
                    parse_fail += 1

    for rec, row in zip(parsed, out.itertuples(index=False)):
        if row.category in (CAT_FUTURE_KNOWN, CAT_FUTURE_UNKNOWN):
            future_point = None
            for dt in (rec["start"], rec["end"]):
                if dt is not None and dt > as_of:
                    future_point = dt
                    break
            if future_point is None:
                future_violation += 1

    # 确定性：同一输入跑两遍，逐条结果必须完全一致
    out2, _, _, _ = build_records(None, DEFAULT_AS_OF)
    deterministic = bool(out.equals(out2))

    # 朴素基线：只解析，不做任何异常判定与修复
    baseline_parsed = 0
    for rec in parsed:
        for key in ("temporal_start", "temporal_end"):
            if has_value(rec[key]):
                dt, _ = parse_time(rec[key])
                if dt is not None:
                    baseline_parsed += 1

    future_total = counts[CAT_FUTURE_KNOWN] + counts[CAT_FUTURE_UNKNOWN]

    return {
        "总条数": total,
        "分类计数": counts,
        "分类合计校验": sum(counts.values()) == total,
        "字段非空数": nonempty_fields,
        "解析失败数": parse_fail,
        "倒挂": {
            "总数": inverted,
            "自动修复": repaired,
            "日界误差": counts[CAT_DAY_BOUNDARY],
            "降级人工": degraded,
            "残留倒挂": still_bad,
            "残留符合预期": still_bad == expected_residual,
            "修复率": pct(repaired, inverted),
        },
        "未来日期": {
            "标记总数": future_total,
            "源已知": counts[CAT_FUTURE_KNOWN],
            "源未知": counts[CAT_FUTURE_UNKNOWN],
            "标记但原始值未超基准日": future_violation,
        },
        "年份异常条数": counts[CAT_YEAR],
        "时区假定为UTC条数": int(out["tz_assumed"].sum()),
        "确定性": deterministic,
        "源级模式": {k: {"月日": "%02d-%02d" % v[0], "命中": v[1], "总数": v[2]}
                     for k, v in patterns.items()},
        "基线对照": {
            "可解析字段数": baseline_parsed,
            "倒挂识别": 0,
            "未来日期识别": 0,
            "年份异常识别": 0,
            "缺失显式区分": 0,
            "修复后残留倒挂": inverted,
        },
    }


def eval_description_seed():
    path = os.path.join(GOLD_DIR, "gold_description_seed.csv")
    if not os.path.exists(path):
        return {"状态": "种子集缺失"}
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    machine = df["机器_判缺陷"] == "是"
    human = df["标注_是否缺陷"] == "是"
    tp = int((machine & human).sum())
    fp = int((machine & ~human).sum())
    fn = int((~machine & human).sum())
    tn = int((~machine & ~human).sum())

    # 类型级核对：只在该类型的主组与「无缺陷」组内比较，避免把
    # 「HTML 组里恰好也有换行」误算成换行多报
    type_specs = [
        ("HTML残留", ["原始HTML", "转义标签"],
         (df["机器_含原始HTML"] == "是") | (df["机器_含转义HTML"] == "是"),
         df["标注_缺陷类型"].str.startswith("HTML")),
        ("换行", ["换行"], df["机器_含换行"] == "是", df["标注_缺陷类型"] == "换行"),
        ("截断", ["截断"], df["机器_截断"] == "是", df["标注_缺陷类型"] == "截断"),
        ("空描述", ["空描述"], df["机器_空描述"] == "是", df["标注_缺陷类型"] == "空描述"),
    ]
    per_type = {}
    for hname, groups, m_all, h_all in type_specs:
        mask = df["缺陷组"].isin(groups + ["无缺陷"])
        m = m_all[mask]
        h = h_all[mask]
        per_type[hname] = {
            "机器标记": int(m.sum()),
            "人工标记": int(h.sum()),
            "同时命中": int((m & h).sum()),
            "机器多报": int((m & ~h).sum()),
            "机器漏报": int((~m & h).sum()),
        }

    clean_ok = df[df["标注_清洗合格"].isin(["是", "否"])]
    return {
        "状态": "已核对",
        "条数": int(len(df)),
        "人工判定缺陷": int(human.sum()),
        "机器判定缺陷": int(machine.sum()),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "准确率": pct(tp + tn, len(df)),
        "精确率": pct(tp, tp + fp),
        "召回率": pct(tp, tp + fn),
        "F1": pct(2 * tp, 2 * tp + fp + fn),
        "分类型": per_type,
        "清洗合格": {
            "可判定条数": int(len(clean_ok)),
            "合格": int((clean_ok["标注_清洗合格"] == "是").sum()),
            "不合格": int((clean_ok["标注_清洗合格"] == "否").sum()),
        },
        "抽样口径": "按机器预判分层，只验证组内判定是否成立，不能估计总体缺陷率",
    }


def eval_time_seed():
    path = os.path.join(GOLD_DIR, "gold_time_seed.csv")
    if not os.path.exists(path):
        return {"状态": "种子集缺失"}
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    agree = df["机器_类别"] == df["标注_类别"]
    repair = df["标注_修复正确"].value_counts().to_dict()
    yes = int(repair.get("是", 0))
    no = int(repair.get("否", 0))
    errors = df.loc[~agree, ["样本编号", "id", "机器_类别", "标注_类别", "标注_说明"]]
    return {
        "状态": "已核对",
        "条数": int(len(df)),
        "类别一致": int(agree.sum()),
        "类别准确率": pct(int(agree.sum()), len(df)),
        "修复正确": yes,
        "修复错误": no,
        "修复不适用": int(repair.get("不适用", 0)),
        "修复正确率": pct(yes, yes + no),
        "错误明细": errors.to_dict("records"),
        "覆盖说明": "未来·源未知(14条)与年份异常(7条)已全量核对，其余类别每类抽 10 条",
    }


def write_markdown(rep):
    d = rep["描述"]
    t = rep["时间"]
    sd = rep["种子集"]["描述"]
    st = rep["种子集"]["时间"]
    L = []
    L.append("# 评测报告（自动生成）\n")
    L.append("生成时间：%s　基准日：%s\n" % (rep["生成时间"], rep["基准日"]))
    L.append("口径：全量指标为**机器判定**（规则可复核）；种子集指标为**人工核对**。\n")
    L.append("\n## 一、描述字段\n")
    L.append("| 指标 | 数值 |\n|---|---|")
    for k, v in d["机器判定"].items():
        L.append("| %s | %s |" % (k, format(v, ",")))
    L.append("\n清洗后残留：")
    L.append("| 指标 | 数值 |\n|---|---|")
    for k, v in d["清洗后"].items():
        if isinstance(v, list):
            continue
        L.append("| %s | %s |" % (k, format(v, ",") if isinstance(v, int) else v))
    L.append("\n基线对照（单正则去标签）：")
    L.append("| 指标 | 本方案 | 朴素基线 |\n|---|---|---|")
    pairs = [("原始标签残留", "原始标签残留条数", "原始标签残留条数"),
             ("转义标签残留", "HTML实体或转义残留条数", "转义标签残留条数"),
             ("HTML实体残留", "HTML实体或转义残留条数", "HTML实体残留条数"),
             ("换行残留", "换行残留条数", "换行残留条数")]
    for name, ours, base in pairs:
        L.append("| %s | %s | %s |" % (name, format(d["清洗后"][ours], ","),
                                       format(d["基线对照"][base], ",")))
    L.append("\n## 二、时间字段\n")
    L.append("| 类别 | 条数 |\n|---|---|")
    for k in ACTIONS:
        L.append("| %s | %s |" % (k, format(t["分类计数"][k], ",")))
    L.append("\n倒挂：总数 %d，自动修复 %d（修复率 %s%%），日界误差 %d，降级人工 %d，残留 %d，符合预期 %s。"
             % (t["倒挂"]["总数"], t["倒挂"]["自动修复"], t["倒挂"]["修复率"],
                t["倒挂"]["日界误差"], t["倒挂"]["降级人工"], t["倒挂"]["残留倒挂"],
                "是" if t["倒挂"]["残留符合预期"] else "否"))
    L.append("\n未来日期：标记 %d（源已知 %d / 源未知 %d），误标 %d。"
             % (t["未来日期"]["标记总数"], t["未来日期"]["源已知"],
                t["未来日期"]["源未知"], t["未来日期"]["标记但原始值未超基准日"]))
    L.append("\n确定性复跑一致：%s；时区假定为 UTC：%d 条。"
             % ("是" if t["确定性"] else "否", t["时区假定为UTC条数"]))
    L.append("\n## 三、人工种子集\n")
    L.append("描述 %d 条：TP %d / FP %d / FN %d / TN %d，准确率 %.2f%%，精确率 %.2f%%，召回率 %.2f%%，F1 %.2f%%。"
             % (sd["条数"], sd["TP"], sd["FP"], sd["FN"], sd["TN"],
                sd["准确率"], sd["精确率"], sd["召回率"], sd["F1"]))
    L.append("\n时间 %d 条：类别一致 %d（%.2f%%），修复动作正确 %d / 可判定 %d（%.2f%%）。"
             % (st["条数"], st["类别一致"], st["类别准确率"], st["修复正确"],
                st["修复正确"] + st["修复错误"], st["修复正确率"]))
    L.append("\n时间种子集的分类分歧：")
    L.append("| 编号 | id | 机器 | 人工 |\n|---|---|---|---|")
    for e in st["错误明细"]:
        L.append("| %s | %s | %s | %s |" % (e["样本编号"], e["id"], e["机器_类别"], e["标注_类别"]))
    L.append("\n> 种子集按机器预判分层，只能验证组内判定是否成立，不能用于估计总体缺陷率。")
    return "\n".join(L)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    desc = eval_description_full()
    time_ = eval_time_full()
    seed_desc = eval_description_seed()
    seed_time = eval_time_seed()

    report = {
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "基准日": DEFAULT_AS_OF,
        "口径": "全量指标为机器判定（规则可复核）；种子集指标为人工核对，来源见标注来源列",
        "数据字典": {"含HTML": DICT_HTML, "截断": DICT_TRUNCATED},
        "描述": desc,
        "时间": time_,
        "种子集": {"描述": seed_desc, "时间": seed_time},
    }

    with open(os.path.join(OUT_DIR, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = write_markdown(report)
    with open(os.path.join(OUT_DIR, "eval_report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    if seed_time.get("错误明细"):
        pd.DataFrame(seed_time["错误明细"]).to_csv(
            os.path.join(OUT_DIR, "eval_time_seed_errors.csv"),
            index=False, encoding="utf-8-sig")

    print("=" * 60)
    print("评测完成")
    print("=" * 60)
    print("描述：清洗后标签残留 %d，实体残留 %d，换行残留 %d，幂等 %d/%d" % (
        desc["清洗后"]["原始标签残留条数"], desc["清洗后"]["HTML实体或转义残留条数"],
        desc["清洗后"]["换行残留条数"], desc["清洗后"]["幂等一致条数"], desc["总条数"]))
    print("描述基线残留：转义 %d，实体 %d，换行 %d" % (
        desc["基线对照"]["转义标签残留条数"], desc["基线对照"]["HTML实体残留条数"],
        desc["基线对照"]["换行残留条数"]))
    print("时间：倒挂 %d，修复 %d，残留 %d（预期 %d），未来 %d，年份异常 %d" % (
        time_["倒挂"]["总数"], time_["倒挂"]["自动修复"], time_["倒挂"]["残留倒挂"],
        time_["倒挂"]["日界误差"] + time_["倒挂"]["降级人工"],
        time_["未来日期"]["标记总数"], time_["年份异常条数"]))
    print("种子集：描述 %d 条准确率 %.2f%%，时间 %d 条类别准确率 %.2f%%" % (
        seed_desc["条数"], seed_desc["准确率"], seed_time["条数"], seed_time["类别准确率"]))
    print("输出：%s" % os.path.join(OUT_DIR, "eval_report.json"))


if __name__ == "__main__":
    main()
