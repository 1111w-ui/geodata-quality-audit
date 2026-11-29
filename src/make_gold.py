# -*- coding: utf-8 -*-
"""分层抽样，导出人工标注模板（描述 500 条 + 时间 307 条）。

抽样按「缺陷类型 × 数据源」分层：
    1. 先按机器判定把记录分到互斥的缺陷组；
    2. 组内按数据源轮转抽取，保证 11 个源在每个组都有席位；
    3. 组内按 id 排序（id 后缀是内容哈希，等价于可复现随机）。

模板保留机器预判列，标注列留空，供人工核对；不含任何伪造的标注值。

用法：
    py -3.13 src/make_gold.py
    py -3.13 src/make_gold.py --desc 200 --time 120   # 小规模模板
"""
import argparse
import json
import os
import re

import pandas as pd

from audit_description import ESCAPED_TAG_RE, HTML_RE, audit_one, load_descriptions
from common import ROOT
from normalize_time import DEFAULT_AS_OF, build_records

GOLD_DIR = os.path.join(ROOT, "gold")
EXCERPT_LEN = 180

# 描述模板：组名 → 目标条数（实际受该组总量限制）
DESC_TARGET = {
    "空描述": 80,
    "转义标签": 20,
    "原始HTML": 100,
    "换行": 60,
    "截断": 100,
    "无缺陷": 140,
}

# 时间模板：组名 → 目标条数（实际受该组总量限制）
TIME_TARGET = {
    "正常": 60,
    "日界误差": 41,
    "真倒挂": 80,
    "未来日期·源已知": 60,
    "未来日期·源未知": 14,
    "不可用·缺失": 45,
    "不可用·年份异常": 7,
    "不可用·不可解析": 0,
}


def round_robin(rows, target):
    """组内按数据源轮转抽取，返回不超过 target 条记录。"""
    if target <= 0:
        return []
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source_adapter"], []).append(r)
    for src in by_src:
        by_src[src].sort(key=lambda r: r["id"])

    picked = []
    sources = sorted(by_src)
    while len(picked) < target and any(by_src.values()):
        for src in sources:
            if by_src[src]:
                picked.append(by_src[src].pop(0))
                if len(picked) >= target:
                    break
    return picked


def desc_group(flags):
    """互斥分组，顺序即优先级。"""
    if flags["is_empty"]:
        return "空描述"
    if flags["has_escaped_html"]:
        return "转义标签"
    if flags["has_html"]:
        return "原始HTML"
    if flags["has_newline"]:
        return "换行"
    if flags["is_truncated"]:
        return "截断"
    return "无缺陷"


def excerpt(text):
    """截取片段并显式标出换行与制表符，避免标注时看不到空白字符。"""
    text = text or ""
    head = text[:EXCERPT_LEN]
    head = head.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return head + ("…" if len(text) > EXCERPT_LEN else "")


def evidence(text):
    """给标注人看的机器证据，说明这一条为什么被判成该组。"""
    text = text or ""
    parts = []
    if not text.strip():
        parts.append("strip 后为空")
    n_tag = len(HTML_RE.findall(text))
    n_esc = len(ESCAPED_TAG_RE.findall(text))
    if n_tag:
        parts.append("原始标签 %d 个" % n_tag)
    if n_esc:
        parts.append("转义标签 %d 个" % n_esc)
    nl = text.count("\n") + text.count("\r")
    if nl:
        first = min([i for i in (text.find("\n"), text.find("\r")) if i >= 0])
        parts.append("换行 %d 个（首个 @%d）" % (nl, first))
    parts.append("长度 %d" % len(text))
    return "；".join(parts)


def build_desc_template(limit_per_group=None):
    df = load_descriptions(None)
    groups = {k: [] for k in DESC_TARGET}
    for row in df.itertuples(index=False):
        flags = audit_one(row.description)
        g = desc_group(flags)
        groups[g].append({
            "id": row.id,
            "source_adapter": row.source_adapter,
            "data_type": row.data_type,
            "raw": row.description,
            "flags": flags,
            "_group": g,
        })

    records = []
    for g, target in DESC_TARGET.items():
        if limit_per_group:
            target = min(target, limit_per_group)
        for item in round_robin(groups[g], target):
            f = item["flags"]
            records.append({
                "字段": "description",
                "缺陷组": g,
                "id": item["id"],
                "source_adapter": item["source_adapter"],
                "data_type": item["data_type"],
                "raw_len": f["raw_len"],
                "raw_excerpt": excerpt(item["raw"]),
                "机器_空描述": "是" if f["is_empty"] else "否",
                "机器_含原始HTML": "是" if f["has_html"] else "否",
                "机器_含转义HTML": "是" if f["has_escaped_html"] else "否",
                "机器_含换行": "是" if f["has_newline"] else "否",
                "机器_截断": "是" if f["is_truncated"] else "否",
                "机器_判缺陷": "否" if g == "无缺陷" else "是",
                "机器_证据": evidence(item["raw"]),
                "标注_是否缺陷": "",
                "标注_缺陷类型": "",
                "标注_清洗合格": "",
                "标注_说明": "",
            })

    out = pd.DataFrame(records)
    if not out.empty:
        out.insert(0, "样本编号", ["D%03d" % (i + 1) for i in range(len(out))])

    available = {g: len(v) for g, v in groups.items()}
    manifest = {
        "分组目标": {**DESC_TARGET},
        "分组可用": available,
        "分组实际": out["缺陷组"].value_counts().to_dict() if not out.empty else {},
        "总条数": int(len(out)),
        "来源分布": out["source_adapter"].value_counts().to_dict() if not out.empty else {},
    }
    return out, manifest


def build_time_template(limit_per_group=None):
    out_df, _, _, as_of = build_records(None, DEFAULT_AS_OF)
    groups = {k: [] for k in TIME_TARGET}
    for row in out_df.itertuples(index=False):
        cat = row.category
        if cat not in groups:
            continue
        groups[cat].append({
            "id": row.id,
            "source_adapter": row.source_adapter,
            "temporal_start": row.temporal_start_raw,
            "temporal_end": row.temporal_end_raw,
            "category": cat,
            "action": row.action,
            "reason": row.reason,
            "confidence": row.confidence,
        })

    records = []
    for g, target in TIME_TARGET.items():
        if limit_per_group:
            target = min(target, limit_per_group)
        for item in round_robin(groups[g], target):
            records.append({
                "字段": "temporal_start/end",
                "缺陷组": g,
                "id": item["id"],
                "source_adapter": item["source_adapter"],
                "temporal_start": item["temporal_start"],
                "temporal_end": item["temporal_end"],
                "机器_类别": item["category"],
                "机器_动作": item["action"],
                "机器_说明": item["reason"],
                "机器_置信度": item["confidence"],
                "标注_类别": "",
                "标注_修复正确": "",
                "标注_说明": "",
            })

    out = pd.DataFrame(records)
    if not out.empty:
        out.insert(0, "样本编号", ["T%03d" % (i + 1) for i in range(len(out))])

    manifest = {
        "基准日": as_of.date().isoformat(),
        "分组目标": {**TIME_TARGET},
        "分组可用": {g: len(v) for g, v in groups.items()},
        "分组实际": out["缺陷组"].value_counts().to_dict() if not out.empty else {},
        "总条数": int(len(out)),
        "来源分布": out["source_adapter"].value_counts().to_dict() if not out.empty else {},
    }
    return out, manifest


def main():
    ap = argparse.ArgumentParser(description="导出人工标注模板")
    ap.add_argument("--desc", type=int, default=None, help="每个缺陷组最多取 N 条")
    ap.add_argument("--time", type=int, default=None, help="每个缺陷组最多取 N 条")
    args = ap.parse_args()

    os.makedirs(GOLD_DIR, exist_ok=True)

    desc_df, desc_manifest = build_desc_template(args.desc)
    time_df, time_manifest = build_time_template(args.time)

    desc_df.to_csv(os.path.join(GOLD_DIR, "gold_description_template.csv"),
                   index=False, encoding="utf-8-sig")
    time_df.to_csv(os.path.join(GOLD_DIR, "gold_time_template.csv"),
                   index=False, encoding="utf-8-sig")

    manifest = {
        "说明": "机器预判 + 空白标注列；标注结果另存为 *_seed.csv，不覆盖模板",
        "描述模板": desc_manifest,
        "时间模板": time_manifest,
    }
    with open(os.path.join(GOLD_DIR, "gold_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=" * 56)
    print("标注模板已导出")
    print("=" * 56)
    print("  描述模板 %d 条：" % desc_manifest["总条数"])
    for g in DESC_TARGET:
        print("    %-10s 可用 %6d，取 %4d" % (
            g, desc_manifest["分组可用"][g], desc_manifest["分组实际"].get(g, 0)))
    print("  时间模板 %d 条：" % time_manifest["总条数"])
    for g in TIME_TARGET:
        print("    %-16s 可用 %6d，取 %4d" % (
            g, time_manifest["分组可用"][g], time_manifest["分组实际"].get(g, 0)))
    print()
    print("输出目录：%s" % GOLD_DIR)


if __name__ == "__main__":
    main()
