from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from core.schema import get_migrations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "app.db"


def _safe_get_streamlit_secret() -> str | None:
    try:
        import streamlit as st  # type: ignore

        candidates = [
            lambda: st.secrets.get("database_url"),
            lambda: st.secrets.get("DATABASE_URL"),
            lambda: st.secrets.get("postgres", {}).get("url"),
            lambda: st.secrets.get("connections", {}).get("wms_db", {}).get("url"),
        ]
        for getter in candidates:
            try:
                value = getter()
            except Exception:
                value = None
            if value:
                return str(value)
    except Exception:
        return None
    return None


def get_database_url() -> str | None:
    for key in ("DATABASE_URL", "PXS_DATABASE_URL", "POSTGRES_URL"):
        value = os.getenv(key)
        if value:
            return value
    return _safe_get_streamlit_secret()


class CompatRow:
    def __init__(self, columns: list[str], values: tuple[Any, ...]):
        self._columns = list(columns)
        self._values = tuple(values)
        self._mapping = dict(zip(self._columns, self._values))

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return self._mapping[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._mapping.get(key, default)

    def keys(self):
        return self._mapping.keys()

    def values(self):
        return self._mapping.values()

    def items(self):
        return self._mapping.items()

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(self._mapping)


_QMARK_RE = re.compile(r"\?")
_NAMED_PARAM_RE = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)")


def _translate_query(sql: str, params: Any = None) -> tuple[str, Any]:
    if params is None:
        return sql, None
    if isinstance(params, dict):
        return _NAMED_PARAM_RE.sub(r"%(\1)s", sql), params
    if isinstance(params, list):
        params = tuple(params)
    elif not isinstance(params, tuple):
        params = (params,)
    return _QMARK_RE.sub("%s", sql), params


class PostgresCompatCursor:
    def __init__(self, raw_cursor, *, dict_rows: bool = False):
        self._raw = raw_cursor
        self._dict_rows = dict_rows

    def execute(self, sql: str, params: Any = None):
        q, p = _translate_query(sql, params)
        self._raw.execute(q, p)
        return self

    def executemany(self, sql: str, seq_of_params):
        if not seq_of_params:
            return self
        if isinstance(seq_of_params, tuple):
            seq_of_params = list(seq_of_params)
        first = seq_of_params[0]
        q, _ = _translate_query(sql, first)
        self._raw.executemany(q, seq_of_params)
        return self

    @property
    def description(self):
        return self._raw.description

    @property
    def rowcount(self):
        return self._raw.rowcount

    def _wrap_row(self, row):
        if row is None or not self._dict_rows:
            return row
        columns = [col[0] for col in (self._raw.description or [])]
        return CompatRow(columns, tuple(row))

    def fetchone(self):
        return self._wrap_row(self._raw.fetchone())

    def fetchall(self):
        rows = self._raw.fetchall()
        if not self._dict_rows:
            return rows
        columns = [col[0] for col in (self._raw.description or [])]
        return [CompatRow(columns, tuple(row)) for row in rows]

    def close(self):
        self._raw.close()

    def __iter__(self):
        for row in self._raw:
            yield self._wrap_row(row)

    def __getattr__(self, item):
        return getattr(self._raw, item)


class PostgresCompatConnection:
    def __init__(self, raw_connection, *, row_factory: bool = True):
        self._raw = raw_connection
        self._row_factory = row_factory

    def cursor(self, *args, **kwargs):
        dict_rows = kwargs.pop("dict_rows", False)
        return PostgresCompatCursor(self._raw.cursor(*args, **kwargs), dict_rows=dict_rows)

    def execute(self, sql: str, params: Any = None):
        cur = self.cursor(dict_rows=self._row_factory)
        cur.execute(sql, params)
        return cur

    def executemany(self, sql: str, seq_of_params):
        cur = self.cursor(dict_rows=False)
        cur.executemany(sql, seq_of_params)
        return cur

    def commit(self):
        return self._raw.commit()

    def rollback(self):
        return self._raw.rollback()

    def close(self):
        return self._raw.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.rollback()
        else:
            self.commit()
        self.close()
        return False

    def __getattr__(self, item):
        return getattr(self._raw, item)


def row_get(row: Any, key: str, index: int | None = None, default: Any = None) -> Any:
    if row is None:
        return default
    try:
        if hasattr(row, "keys") and key in row.keys():
            return row[key]
    except Exception:
        pass
    if index is not None:
        try:
            return row[index]
        except Exception:
            pass
    return default


def using_postgres() -> bool:
    return bool(get_database_url())


def backend_name() -> str:
    return "postgres" if using_postgres() else "sqlite"


def backend_label() -> str:
    if using_postgres():
        url = get_database_url() or ""
        safe = re.sub(r"://([^:/]+):([^@]+)@", r"://\1:***@", url)
        return f"PostgreSQL remoto ({safe})"
    return f"SQLite local ({DEFAULT_DB_PATH})"


def ensure_data_dir(db_path: Path | str | None = None) -> Path:
    final_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    final_path.parent.mkdir(parents=True, exist_ok=True)
    return final_path


def get_connection(
    db_path: Path | str | None = None,
    *,
    row_factory: bool = True,
):
    database_url = get_database_url()
    if database_url:
        import psycopg2

        raw = psycopg2.connect(database_url)
        raw.autocommit = False
        return PostgresCompatConnection(raw, row_factory=row_factory)

    final_path = ensure_data_dir(db_path)
    conn = sqlite3.connect(final_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    if row_factory:
        conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[Any]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def table_exists(conn: Any, table_name: str) -> bool:
    if using_postgres():
        row = conn.execute(
            """
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = current_schema()
              AND table_name = ?
            LIMIT 1
            """,
            (table_name,),
        ).fetchone()
        return row is not None
    row = conn.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        LIMIT 1
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def _column_exists(conn: Any, table_name: str, column_name: str) -> bool:
    try:
        if using_postgres():
            rows = conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = current_schema()
                  AND table_name = ?
                """,
                (table_name,),
            ).fetchall()
            for row in rows:
                if str(row_get(row, "column_name", 0, "")) == column_name:
                    return True
            return False
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    except Exception:
        return False
    for row in rows:
        name = row_get(row, "name", 1, "")
        if str(name) == column_name:
            return True
    return False


def get_applied_migration_versions(conn: Any) -> set[int]:
    if not table_exists(conn, "schema_migrations"):
        return set()
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {int(row_get(row, "version", 0, 0)) for row in rows}


def apply_migrations(conn: Any) -> list[int]:
    applied_now: list[int] = []
    ts_default = "CURRENT_TIMESTAMP" if using_postgres() else "(datetime('now'))"
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """
    )
    applied_versions = get_applied_migration_versions(conn)
    for migration in get_migrations(backend_name()):
        if migration.version in applied_versions:
            continue
        for statement in migration.statements:
            try:
                conn.execute(statement)
            except Exception as exc:
                msg = str(exc).lower()
                if any(token in msg for token in [
                    "duplicate column name",
                    "already exists",
                    "duplicate_table",
                    "duplicate_column",
                ]):
                    continue
                raise
        conn.execute(
            """
            INSERT INTO schema_migrations (version, name, applied_at)
            VALUES (?, ?, ?)
            """,
            (migration.version, migration.name, now_iso()),
        )
        applied_now.append(migration.version)
    return applied_now


def init_db(db_path: Path | str | None = None) -> str:
    if not using_postgres():
        ensure_data_dir(db_path)
    with db_session(db_path) as conn:
        apply_migrations(conn)
    return backend_label()


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _active_clause(conn: Any, table_name: str) -> str:
    return "COALESCE(is_active, 1) = 1" if _column_exists(conn, table_name, "is_active") else "1 = 1"


def get_latest_program_version_id(conn: Any) -> Optional[int]:
    row = conn.execute(
        f"""
        SELECT id
        FROM programa_versiones
        WHERE {_active_clause(conn, 'programa_versiones')}
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    return int(row_get(row, "id", 0))


def get_latest_corte_id(conn: Any) -> Optional[int]:
    row = conn.execute(
        f"""
        SELECT id
        FROM pxs_cortes
        WHERE {_active_clause(conn, 'pxs_cortes')}
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    return int(row_get(row, "id", 0))


def get_previous_corte_id(conn: Any) -> Optional[int]:
    row = conn.execute(
        f"""
        SELECT id
        FROM pxs_cortes
        WHERE {_active_clause(conn, 'pxs_cortes')}
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
        LIMIT 1 OFFSET 1
        """
    ).fetchone()
    if row is None:
        return None
    return int(row_get(row, "id", 0))


def get_previous_active_corte_id(conn: Any, corte_id: int) -> Optional[int]:
    row = conn.execute(
        f"""
        SELECT id
        FROM pxs_cortes
        WHERE {_active_clause(conn, 'pxs_cortes')}
          AND id <> ?
          AND (fecha_corte < (SELECT fecha_corte FROM pxs_cortes WHERE id = ?)
               OR (fecha_corte = (SELECT fecha_corte FROM pxs_cortes WHERE id = ?)
                   AND hora_corte < (SELECT hora_corte FROM pxs_cortes WHERE id = ?))
               OR (fecha_corte = (SELECT fecha_corte FROM pxs_cortes WHERE id = ?)
                   AND hora_corte = (SELECT hora_corte FROM pxs_cortes WHERE id = ?)
                   AND id < ?))
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
        LIMIT 1
        """,
        (corte_id, corte_id, corte_id, corte_id, corte_id, corte_id, corte_id),
    ).fetchone()
    if row is None:
        return None
    return int(row_get(row, "id", 0))


def list_pxs_cortes(conn: Any, *, include_inactive: bool = False, limit: int | None = None) -> list[Any]:
    sql = f"""
        SELECT id, nombre_archivo, fecha_corte, hora_corte, fecha_carga,
               pedidos_activos_detectados, pedidos_enviados_detectados,
               COALESCE(notas, '') AS notas,
               COALESCE(is_active, 1) AS is_active,
               inactive_reason,
               inactive_at
        FROM pxs_cortes
        {'WHERE 1 = 1' if include_inactive else 'WHERE ' + _active_clause(conn, 'pxs_cortes')}
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
    """
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql).fetchall()


def list_program_versions(conn: Any, *, include_inactive: bool = False, limit: int | None = None) -> list[Any]:
    sql = f"""
        SELECT id, nombre_archivo, fecha_carga, COALESCE(notas, '') AS notas,
               COALESCE(is_active, 1) AS is_active,
               inactive_reason,
               inactive_at
        FROM programa_versiones
        {'WHERE 1 = 1' if include_inactive else 'WHERE ' + _active_clause(conn, 'programa_versiones')}
        ORDER BY id DESC
    """
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql).fetchall()


def set_pxs_corte_active(conn: Any, corte_id: int, is_active: bool, reason: str | None = None) -> None:
    if is_active:
        conn.execute(
            """
            UPDATE pxs_cortes
            SET is_active = 1,
                inactive_reason = NULL,
                inactive_at = NULL
            WHERE id = ?
            """,
            (corte_id,),
        )
    else:
        conn.execute(
            """
            UPDATE pxs_cortes
            SET is_active = 0,
                inactive_reason = ?,
                inactive_at = ?
            WHERE id = ?
            """,
            (reason, now_iso(), corte_id),
        )


def set_program_version_active(conn: Any, version_id: int, is_active: bool, reason: str | None = None) -> None:
    if is_active:
        conn.execute(
            """
            UPDATE programa_versiones
            SET is_active = 1,
                inactive_reason = NULL,
                inactive_at = NULL
            WHERE id = ?
            """,
            (version_id,),
        )
    else:
        conn.execute(
            """
            UPDATE programa_versiones
            SET is_active = 0,
                inactive_reason = ?,
                inactive_at = ?
            WHERE id = ?
            """,
            (reason, now_iso(), version_id),
        )


def get_file_hash_exists(conn: Any, table_name: str, hash_value: str) -> bool:
    if table_name not in {"programa_versiones", "pxs_cortes"}:
        raise ValueError(f"Tabla no permitida para búsqueda por hash: {table_name}")
    sql = f"SELECT 1 FROM {table_name} WHERE hash_archivo = ? LIMIT 1"
    row = conn.execute(sql, (hash_value,)).fetchone()
    return row is not None


def insert_and_get_id(conn: Any, sql: str, params: tuple[Any, ...] | list[Any]) -> int:
    if using_postgres():
        cursor = conn.execute(f"{sql.strip().rstrip(';')} RETURNING id", params)
        row = cursor.fetchone()
        return int(row_get(row, "id", 0))
    cursor = conn.execute(sql, params)
    return int(cursor.lastrowid)


def main() -> None:
    target = init_db()
    print(f"Base de datos inicializada correctamente en: {target}")


if __name__ == "__main__":
    main()
