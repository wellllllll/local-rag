"""在老版本系统 SQLite 上为 Chroma 提供兼容的新版 SQLite。

只在 Python 启动时自动执行；若系统 sqlite >= 3.35 或未安装 pysqlite3，则不做任何事。
"""
import sys

try:
    import sqlite3

    if sqlite3.sqlite_version_info < (3, 35, 0):
        import pysqlite3

        sys.modules["sqlite3"] = pysqlite3
except Exception:
    pass
