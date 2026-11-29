# -*- coding: utf-8 -*-
"""时间字段规范化：解析、六类判定、修复动作记录。

用法：
    py -3.13 src/normalize_time.py
    py -3.13 src/normalize_time.py --limit 500
    py -3.13 src/normalize_time.py --as-of 2026-11-30

判定顺序（顺序不可调换，否则会更早命中更宽的类别）：
    缺失 → 不可解析 → 倒挂（日界误差 / 真倒挂）→ 未来日期 → 年份异常 → 正常
"""
import argparse
import json
import os
from collections import Counter
from datetime import date, datetime, time, timezone

import pandas as pd

from common import ROOT, connect

OUT_DIR = os.path.join(ROOT, "outputs")

# 基准日：固定值保证多次运行结果一致，可用 --as-of 覆盖
DEFAULT_AS_OF = "2026-11-30"
# 修复后的合理年份窗口，用于判断「交换起止」是否可信
SANE_MIN_YEAR = 1900
# 倒挂幅度不超过该值，判为日界 / 精度误差而不修复
DAY_TOLERANCE_SECONDS = 86400
# 一个数据源的未来日期中，同一时刻占比达到该阈值，视为已知的适配器模式
PATTERN_RATIO = 0.9
PATTERN_MIN_RECORDS = 20

CAT_NORMAL = "正常"
CAT_DAY_BOUNDARY = "日界误差"
CAT_INVERSION = "真倒挂"
CAT_FUTURE_KNOWN = "未来日期·源已知"
CAT_FUTURE_UNKNOWN = "未来日期·源未知"
CAT_MISSING = "不可用·缺失"
CAT_UNPARSABLE = "不可用·不可解析"
CAT_YEAR = "不可用·年份异常"

ACTIONS = {
    CAT_NORMAL: "统一为 UTC ISO 8601",
    CAT_DAY_BOUNDARY: "仅标记，保留原值",
    CAT_INVERSION: "交换起止，保留原值",
    CAT_FUTURE_KNOWN: "标记为适配器错误，排除出时间分析",
    CAT_FUTURE_UNKNOWN: "标记待人工判定",
    CAT_MISSING: "不参与时间统计",
    CAT_UNPARSABLE: "不参与时间统计",
    CAT_YEAR: "不参与时间统计",
}


def parse_time(value):
    """解析 ISO 8601，返回 (datetime 或 None, 是否假定时区)。"""
    if value is None:
        return None, False
    text = str(value).strip()
    if not text:
        return None, False
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None, False
    assumed = dt.tzinfo is None
    if assumed:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt, assumed


def iso(dt):
    """统一输出格式：UTC、秒精度、带 Z。"""
    if dt is None:
        return ""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def in_sane_range(dt, as_of):
    """年份是否落在可接受的窗口内。"""
    return dt is not None and SANE_MIN_YEAR <= dt.year <= as_of.year + 1


def load_rows(limit=None):
    sql = ("SELECT id, title, source_adapter, temporal_start, temporal_end "
           "FROM datasets")
    if limit:
        sql += " ORDER BY substr(id, instr(id, '_') + 1) LIMIT %d" % int(limit)
    con = connect()
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.close()
    return pd.DataFrame(rows, columns=[
        "id", "title", "source_adapter", "temporal_start", "temporal_end"])


def detect_future_patterns(parsed, as_of):
    """从数据本身识别「未来日期」的源级固定模式，不硬编码源名。

    实测 stac 源的未来起点有 99.5% 落在 01-01（00:00 或 12:00），
    因此以「月-日」为指纹而不是时刻，才能覆盖同一天的两个时刻。
    返回 {source_adapter: ((月, 日), 命中数, 总数)}。
    """
    buckets = {}
    for rec in parsed:
        for key in ("start", "end"):
            dt = rec[key]
            if dt is not None and dt > as_of:
                buckets.setdefault(rec["source_adapter"], []).append((dt.month, dt.day))
                break

    patterns = {}
    for source, keys in buckets.items():
        if len(keys) < PATTERN_MIN_RECORDS:
            continue
        md, count = Counter(keys).most_common(1)[0]
        if count / len(keys) >= PATTERN_RATIO:
            patterns[source] = (md, count, len(keys))
    return patterns


def has_value(value):
    """判断原始字段是否非空。pandas 会把 None 读成 NaN，需先归一。"""
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    return str(value).strip() != ""


def classify(rec, as_of, patterns):
    """返回 (类别, 修复后起点, 修复后终点, 说明, 置信度)。"""
    start, end = rec["start"], rec["end"]
    raw_s, raw_e = rec["temporal_start"], rec["temporal_end"]
    has_s, has_e = has_value(raw_s), has_value(raw_e)

    # 有原始值却解析失败，单独归类，不能被「缺失」掩盖
    if (has_s and start is None) or (has_e and end is None):
        return CAT_UNPARSABLE, None, None, "时间字段存在但无法解析", "高"

    if not has_s and not has_e:
        return CAT_MISSING, None, None, "起止均为空", "高"

    if start is not None and end is not None and start > end:
        gap = (start - end).total_seconds()
        if gap <= DAY_TOLERANCE_SECONDS:
            return (CAT_DAY_BOUNDARY, start, end,
                    "倒挂 %.0f 秒，判定为日界或精度误差" % gap, "中")
        swapped_ok = in_sane_range(end, as_of) and in_sane_range(start, as_of)
        if swapped_ok:
            return (CAT_INVERSION, end, start,
                    "倒挂 %.0f 天，交换后两端均在合理年份" % (gap / 86400), "高")
        return (CAT_FUTURE_UNKNOWN if max(start, end) > as_of else CAT_YEAR,
                start, end,
                "倒挂 %.0f 天，交换后仍超出合理年份，降级人工判定" % (gap / 86400), "低")

    future_point = None
    if start is not None and start > as_of:
        future_point = start
    elif end is not None and end > as_of:
        future_point = end

    if future_point is not None:
        pat = patterns.get(rec["source_adapter"])
        if pat and (future_point.month, future_point.day) == pat[0]:
            return (CAT_FUTURE_KNOWN, start, end,
                    "%s 源 %d 条未来日期中 %d 条落在 %02d-%02d，判定为占位值模式"
                    % (rec["source_adapter"], pat[2], pat[1], pat[0][0], pat[0][1]), "中")
        return (CAT_FUTURE_UNKNOWN, start, end,
                "未来日期 %s 无匹配的源级模式" % future_point.date().isoformat(), "低")

    for dt in (start, end):
        if dt is not None and not (SANE_MIN_YEAR <= dt.year <= as_of.year + 1):
            return (CAT_YEAR, start, end,
                    "年份 %d 超出可接受范围" % dt.year, "低")

    return CAT_NORMAL, start, end, "", "高"


def build_records(limit=None, as_of_str=DEFAULT_AS_OF):
    """解析并分类，返回 (逐条记录 DataFrame, parsed, 源级模式, 基准日)。

    CLI 与评测脚本共用这一条链路，避免两处实现出现口径漂移。
    """
    as_of = datetime.combine(date.fromisoformat(as_of_str),
                             time(23, 59, 59), tzinfo=timezone.utc)
    df = load_rows(limit)

    parsed = []
    for row in df.itertuples(index=False):
        s, s_assumed = parse_time(row.temporal_start)
        e, e_assumed = parse_time(row.temporal_end)
        parsed.append({
            "id": row.id, "title": row.title,
            "source_adapter": row.source_adapter,
            "temporal_start": row.temporal_start, "temporal_end": row.temporal_end,
            "start": s, "end": e,
            "tz_assumed": bool(s_assumed or e_assumed),
        })

    patterns = detect_future_patterns(parsed, as_of)

    records = []
    for rec in parsed:
        cat, new_start, new_end, reason, conf = classify(rec, as_of, patterns)
        records.append({
            "id": rec["id"],
            "title": rec["title"],
            "source_adapter": rec["source_adapter"],
            "temporal_start_raw": rec["temporal_start"],
            "temporal_end_raw": rec["temporal_end"],
            "start_utc": iso(new_start),
            "end_utc": iso(new_end),
            "category": cat,
            "action": ACTIONS[cat],
            "reason": reason,
            "tz_assumed": rec["tz_assumed"],
            "confidence": conf,
        })

    return pd.DataFrame(records), parsed, patterns, as_of


def main():
    ap = argparse.ArgumentParser(description="时间字段规范化")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条")
    ap.add_argument("--as-of", default=DEFAULT_AS_OF, help="未来判定的基准日")
    ap.add_argument("--sample", type=int, default=12, help="每类抽样条数")
    args = ap.parse_args()

    out, parsed, patterns, as_of = build_records(args.limit, args.as_of)
    if out.empty:
        print("没有读到数据，请检查数据库路径。")
        return

    records = out.to_dict("records")
    total = len(out)

    # ---- 复检：修复后仍倒挂的记录，应当只剩「日界误差」与降级人工的 ----
    still_bad = 0
    for r in records:
        if r["start_utc"] and r["end_utc"] and r["start_utc"] > r["end_utc"]:
            still_bad += 1
    repaired = int((out["category"] == CAT_INVERSION).sum())
    degraded = int(out["reason"].str.contains("降级人工判定").sum())

    counts = out["category"].value_counts().to_dict()

    # 倒挂总数按解析后的 datetime 精确统计
    inverted = 0
    for rec in parsed:
        if rec["start"] and rec["end"] and rec["start"] > rec["end"]:
            inverted += 1

    summary = {
        "总条数": total,
        "基准日": as_of.date().isoformat(),
        "分类计数": {k: int(counts.get(k, 0)) for k in ACTIONS},
        "倒挂总数": inverted,
        "自动修复条数": repaired,
        "倒挂降级人工条数": degraded,
        "倒挂修复率": "%.1f%%" % (100.0 * repaired / inverted) if inverted else "0%",
        "时区为假定值的条数": int(out["tz_assumed"].sum()),
        "复检残留倒挂条数": still_bad,
        "源级模式": {k: {"月日": "%02d-%02d" % v[0], "命中": v[1], "总数": v[2]}
                     for k, v in patterns.items()},
    }

    # ---- 分层抽样对照 ----
    samples = []
    for cat in ACTIONS:
        part = out[out["category"] == cat].head(args.sample)
        samples.append(part)
    sample_df = pd.concat(samples, ignore_index=True) if samples else out.head(0)

    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(os.path.join(OUT_DIR, "time_audit.csv"),
               index=False, encoding="utf-8-sig")
    sample_df.to_csv(os.path.join(OUT_DIR, "time_clean_sample.csv"),
                     index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "time_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 56)
    print("时间字段规范化（共 %d 条，基准日 %s）" % (total, as_of.date()))
    print("=" * 56)
    for cat, action in ACTIONS.items():
        n = counts.get(cat, 0)
        print("  %-16s %6d  (%5.1f%%)  %s" % (cat, n, 100.0 * n / total, action))
    print()
    print("  倒挂总数        %6d" % inverted)
    print("  自动修复        %6d  (修复率 %s)" % (repaired, summary["倒挂修复率"]))
    print("  降级人工        %6d" % degraded)
    print("  复检残留倒挂    %6d  (应等于未修复的倒挂数 %d)" % (still_bad, inverted - repaired))
    print("  时区假定为 UTC  %6d" % int(out["tz_assumed"].sum()))
    print()
    if patterns:
        print("  源级未来日期模式：")
        for src, v in patterns.items():
            print("    %-10s 月日 %02d-%02d，命中 %d/%d" % (src, v[0][0], v[0][1], v[1], v[2]))
    print()
    print("输出目录：%s" % OUT_DIR)


if __name__ == "__main__":
    main()
