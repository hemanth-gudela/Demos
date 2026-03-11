"""
connection.py — Azure CLI token-based pyodbc connection to Fabric Gold SQL Database.
"""

import json
import struct
import subprocess

import pyodbc

_conn: pyodbc.Connection | None = None


def _is_alive(conn: pyodbc.Connection) -> bool:
    try:
        conn.cursor().execute("SELECT 1")
        return True
    except Exception:
        return False


def _build_token_struct(gold_server: str) -> bytes:
    token_json = subprocess.check_output(
        ["az", "account", "get-access-token", "--resource", "https://database.windows.net/"],
        text=True,
    )
    token_str = json.loads(token_json)["accessToken"]
    token_bytes = token_str.encode("utf-16-le")
    return struct.pack(f"<I{len(token_bytes)}s", len(token_bytes), token_bytes)


def get_connection(gold_server: str, gold_db: str) -> pyodbc.Connection:
    """Return a cached pyodbc connection, reconnecting if the connection is no longer alive."""
    global _conn

    if _conn is not None and _is_alive(_conn):
        return _conn

    token_struct = _build_token_struct(gold_server)
    conn = pyodbc.connect(
        f"DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={gold_server},1433;"
        f"DATABASE={gold_db};Encrypt=yes;TrustServerCertificate=no;",
        attrs_before={1256: token_struct},
    )
    conn.autocommit = True
    _conn = conn
    return _conn
