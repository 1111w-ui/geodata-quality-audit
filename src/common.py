# -*- coding: utf-8 -*-
"""公共工具：定位数据包、只读打开数据库。"""
import os
import sqlite3

# 项目根目录（src 的上一级）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 默认数据包路径，可用环境变量 GEODATA_DB 覆盖
DEFAULT_DB = os.path.join(ROOT, "..", "工程实训数据包-v1.0", "geodata-teaching.db")


def db_path():
    """返回数据库的绝对路径。"""
    return os.path.abspath(os.environ.get("GEODATA_DB", DEFAULT_DB))


def connect():
    """打开只读连接，防止误改原始数据。"""
    path = db_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到数据库：%s\n请把数据包放在默认位置，或设置环境变量 GEODATA_DB。" % path)
    con = sqlite3.connect(path)
    con.execute("PRAGMA query_only = ON")
    return con
