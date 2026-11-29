# -*- coding: utf-8 -*-
"""审计 description 字段：HTML 残留、换行、超长截断、空值。

用法：
    py -3.13 src/audit_description.py
    py -3.13 src/audit_description.py --limit 200
"""
import argparse
import json
import os
import re
from html.parser import HTMLParser

import pandas as pd

from common import ROOT, connect

OUT_DIR = os.path.join(ROOT, "outputs")
# 粗口径：任意尖括号片段。会命中「<50 y」「<1 m」这类不等式，只能用于初筛
HTML_RE = re.compile(r"<[^>]+>")
# 标签口径：尖括号后必须是标签名。用于判定「是否真的含 HTML 标签」
TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]*)?/?>")
# 转义标签：&lt;p&gt;、&lt;/em&gt;。尖括号内允许继续出现 &#61; 这类实体，
# 否则 seaturtle 那种整段被转义的链接无法还原
ESCAPED_TAG_RE = re.compile(r"&lt;(/?[A-Za-z][A-Za-z0-9]*)((?:&[^;]+;|[^&])*?)&gt;")
WS_RE = re.compile(r"\s+")
TRUNCATE_LEN = 1000          # 数据包把描述硬截断在这个长度
SAMPLE_SIZE = 100            # 清洗前后对照样例的条数

# 这些标签代表换行或分段，清洗时补一个空格，避免单词粘连
BLOCK_TAGS = {"br", "p", "div", "li", "tr", "td", "h1", "h2", "h3", "h4", "h5", "h6"}


class _TextExtractor(HTMLParser):
    """把 HTML 片段转成纯文本，同时处理 &amp; 这类实体。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts = []

    def handle_starttag(self, tag, attrs):
        if tag in BLOCK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data):
        self._parts.append(data)

    def text(self):
        return WS_RE.sub(" ", "".join(self._parts)).strip()


def _strip_once(text):
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    return parser.text()


def _decode_escaped_tags(text):
    """把 &lt;p&gt; 这类转义标签还原成真标签；“&lt; 40”这种不等号保持原样。"""
    return ESCAPED_TAG_RE.sub(
        lambda m: "<%s%s>" % (m.group(1), m.group(2)), text)


def strip_html(text):
    """剥掉 HTML 标签并折叠空白，迭代到不动点以保证幂等。

    数据里存在两层转义（&amp;lt;b&amp;gt;）和内层实体的标签
    （&lt;a href&#61;...&gt;），单次解析处理不干净；重复「还原 + 解析」
    最多 4 轮，正常情况下第 2 轮即稳定。
    """
    if not text:
        return ""
    current = text
    for _ in range(4):
        cleaned = _strip_once(_decode_escaped_tags(current))
        if cleaned == current:
            return cleaned
        current = cleaned
    return current


def audit_one(text):
    """返回单条描述的缺陷标记。has_html 用标签名口径，避免不等式误报。"""
    text = text or ""
    return {
        "has_html": bool(TAG_RE.search(text)),
        "has_escaped_html": bool(ESCAPED_TAG_RE.search(text)),
        "has_newline": ("\n" in text) or ("\r" in text),
        "is_truncated": len(text) >= TRUNCATE_LEN,
        "is_empty": not text.strip(),
        "raw_len": len(text),
    }


def load_descriptions(limit=None):
    """从数据库读出 id / title / description / data_type / source_adapter。"""
    sql = "SELECT id, title, description, data_type, source_adapter FROM datasets"
    if limit:
        # id 前缀是数据源名，只按 id 排序会抽出单一来源；
        # 按下划线后的哈希段排序，等价于随机抽样
        sql += " ORDER BY substr(id, instr(id, '_') + 1) LIMIT %d" % int(limit)

    con = connect()
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.close()

    return pd.DataFrame(rows, columns=["id", "title", "description",
                                       "data_type", "source_adapter"])


def main():
    ap = argparse.ArgumentParser(description="审计 description 字段")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条，便于快速试跑")
    args = ap.parse_args()

    df = load_descriptions(args.limit)
    if df.empty:
        print("没有读到数据，请检查数据库路径。")
        return

    flags = pd.DataFrame([audit_one(t) for t in df["description"]], index=df.index)
    result = pd.concat([df[["id", "title"]], flags], axis=1)

    total = len(result)
    # 原始标签 + 转义实体，合并成一个「含 HTML」口径
    html_mask = result["has_html"] | result["has_escaped_html"]
    issue_mask = (html_mask | result["has_newline"]
                  | result["is_truncated"] | result["is_empty"])

    summary = {
        "总条数": total,
        "空描述": int(result["is_empty"].sum()),
        "含 HTML 标签": int(result["has_html"].sum()),
        "含转义 HTML 标签": int(result["has_escaped_html"].sum()),
        "含 HTML（去重合计）": int(html_mask.sum()),
        "含换行符": int(result["has_newline"].sum()),
        "超长截断(>=1000字)": int(result["is_truncated"].sum()),
        "至少一项缺陷": int(issue_mask.sum()),
    }

    # 清洗前后对照：只挑有 HTML 或换行的记录
    need_clean = result[html_mask | result["has_newline"]].head(SAMPLE_SIZE)
    sample = pd.DataFrame({
        "id": need_clean["id"],
        "title": need_clean["title"],
        "raw": df.loc[need_clean.index, "description"],
        "cleaned": df.loc[need_clean.index, "description"].map(strip_html),
    })

    os.makedirs(OUT_DIR, exist_ok=True)
    result.to_csv(os.path.join(OUT_DIR, "description_audit.csv"),
                  index=False, encoding="utf-8-sig")
    sample.to_csv(os.path.join(OUT_DIR, "description_clean_sample.csv"),
                  index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 50)
    print("描述字段审计（共 %d 条）" % total)
    print("=" * 50)
    for k, v in summary.items():
        if k == "总条数":
            continue
        print("  %-16s %5d  (%.1f%%)" % (k, v, 100.0 * v / total))
    print()
    print("输出目录：%s" % OUT_DIR)


if __name__ == "__main__":
    main()
