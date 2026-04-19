from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

Dialect = Literal["sqlite", "postgres"]


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]


def _pk_column(dialect: Dialect) -> str:
    if dialect == "postgres":
        return "BIGSERIAL PRIMARY KEY"
    return "INTEGER PRIMARY KEY AUTOINCREMENT"


def _timestamp_default(dialect: Dialect) -> str:
    if dialect == "postgres":
        return "CURRENT_TIMESTAMP"
    return "(datetime('now'))"


def _base_schema_statements(dialect: Dialect) -> tuple[str, ...]:
    pk = _pk_column(dialect)
    ts_default = _timestamp_default(dialect)
    return (
        f"""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS programa_versiones (
            id {pk},
            nombre_archivo TEXT NOT NULL,
            hash_archivo TEXT NOT NULL UNIQUE,
            fecha_carga TEXT NOT NULL,
            notas TEXT
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS programa_pedidos (
            id {pk},
            version_id BIGINT NOT NULL,
            pedido_id TEXT NOT NULL,
            cliente TEXT,
            semana TEXT,
            fecha_produccion TEXT,
            fecha_logistica TEXT,
            observacion_inconveniente TEXT,
            raw_json TEXT,
            FOREIGN KEY (version_id) REFERENCES programa_versiones(id)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS pxs_cortes (
            id {pk},
            nombre_archivo TEXT NOT NULL,
            hash_archivo TEXT NOT NULL UNIQUE,
            fecha_corte TEXT NOT NULL,
            hora_corte TEXT NOT NULL,
            fecha_carga TEXT NOT NULL,
            pedidos_activos_detectados INTEGER NOT NULL DEFAULT 0,
            lineas_activas_detectadas INTEGER NOT NULL DEFAULT 0,
            pedidos_enviados_detectados INTEGER NOT NULL DEFAULT 0,
            notas TEXT
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS pxs_activos_lineas (
            id {pk},
            corte_id BIGINT NOT NULL,
            pedido_id TEXT NOT NULL,
            cliente TEXT,
            producto TEXT,
            cantidad DOUBLE PRECISION NOT NULL DEFAULT 0,
            existente DOUBLE PRECISION NOT NULL DEFAULT 0,
            faltante DOUBLE PRECISION NOT NULL DEFAULT 0,
            raw_descripcion TEXT,
            raw_json TEXT,
            FOREIGN KEY (corte_id) REFERENCES pxs_cortes(id)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS pxs_enviados_lineas (
            id {pk},
            corte_id BIGINT NOT NULL,
            pedido_id TEXT NOT NULL,
            cliente TEXT,
            producto TEXT,
            cantidad_enviada DOUBLE PRECISION NOT NULL DEFAULT 0,
            raw_descripcion TEXT,
            raw_json TEXT,
            FOREIGN KEY (corte_id) REFERENCES pxs_cortes(id)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_programa_pedidos_version_id
        ON programa_pedidos(version_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_programa_pedidos_pedido_id
        ON programa_pedidos(pedido_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_programa_pedidos_version_pedido
        ON programa_pedidos(version_id, pedido_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_cortes_fecha_hora
        ON pxs_cortes(fecha_corte, hora_corte)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_activos_lineas_corte_id
        ON pxs_activos_lineas(corte_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_activos_lineas_pedido_id
        ON pxs_activos_lineas(pedido_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_activos_lineas_corte_pedido
        ON pxs_activos_lineas(corte_id, pedido_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_enviados_lineas_corte_id
        ON pxs_enviados_lineas(corte_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_enviados_lineas_pedido_id
        ON pxs_enviados_lineas(pedido_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pxs_enviados_lineas_corte_pedido
        ON pxs_enviados_lineas(corte_id, pedido_id)
        """,
    )


def _activation_flags_statements(dialect: Dialect) -> tuple[str, ...]:
    if dialect == "postgres":
        return (
            "ALTER TABLE programa_versiones ADD COLUMN IF NOT EXISTS is_active INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE programa_versiones ADD COLUMN IF NOT EXISTS inactive_reason TEXT",
            "ALTER TABLE programa_versiones ADD COLUMN IF NOT EXISTS inactive_at TEXT",
            "ALTER TABLE pxs_cortes ADD COLUMN IF NOT EXISTS is_active INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE pxs_cortes ADD COLUMN IF NOT EXISTS inactive_reason TEXT",
            "ALTER TABLE pxs_cortes ADD COLUMN IF NOT EXISTS inactive_at TEXT",
            "CREATE INDEX IF NOT EXISTS idx_programa_versiones_active ON programa_versiones(is_active, id)",
            "CREATE INDEX IF NOT EXISTS idx_pxs_cortes_active ON pxs_cortes(is_active, fecha_corte, hora_corte, id)",
        )
    return (
        "ALTER TABLE programa_versiones ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE programa_versiones ADD COLUMN inactive_reason TEXT",
        "ALTER TABLE programa_versiones ADD COLUMN inactive_at TEXT",
        "ALTER TABLE pxs_cortes ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE pxs_cortes ADD COLUMN inactive_reason TEXT",
        "ALTER TABLE pxs_cortes ADD COLUMN inactive_at TEXT",
        "CREATE INDEX IF NOT EXISTS idx_programa_versiones_active ON programa_versiones(is_active, id)",
        "CREATE INDEX IF NOT EXISTS idx_pxs_cortes_active ON pxs_cortes(is_active, fecha_corte, hora_corte, id)",
    )


def get_migrations(dialect: Dialect = "sqlite") -> tuple[Migration, ...]:
    return (
        Migration(
            version=1,
            name="base_schema",
            statements=_base_schema_statements(dialect),
        ),
        Migration(
            version=2,
            name="activation_flags",
            statements=_activation_flags_statements(dialect),
        ),
    )


def iter_all_statements(dialect: Dialect = "sqlite") -> Iterable[str]:
    for migration in get_migrations(dialect):
        for statement in migration.statements:
            yield statement
