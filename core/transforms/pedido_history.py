from __future__ import annotations

from typing import Iterable

import pandas as pd
import sqlite3

from core.db import get_latest_program_version_id
from core.transforms.pedido_summary import compute_porcentaje


def _pedido_key(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text or text == 'NAN':
        return None
    if '-' in text:
        serie, folio = text.split('-', 1)
    else:
        import re
        m = re.match(r'^([A-Z]{2,4}\d?)(\d+)$', text)
        if not m:
            return text
        serie, folio = m.group(1), m.group(2)
    import re
    digits = re.sub(r'\D', '', folio)
    if not digits:
        return serie
    return f"{serie}|{int(digits)}"


HISTORY_COLUMNS = [
    "pedido_id",
    "cliente",
    "corte_id",
    "fecha_corte",
    "hora_corte",
    "fecha_hora_corte",
    "corte_label",
    "cantidad_total",
    "existente_total",
    "faltante_total",
    "porcentaje_completado",
    "semana",
    "fecha_produccion",
    "fecha_logistica",
    "observacion_inconveniente",
]


def _empty_history_df() -> pd.DataFrame:
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def get_pedido_activos_history(conn: sqlite3.Connection, pedido_ids: Iterable[str]) -> pd.DataFrame:
    pedido_ids = [p for p in pedido_ids if p]
    if not pedido_ids:
        return pd.DataFrame(
            columns=[
                "pedido_id",
                "cliente",
                "corte_id",
                "cantidad",
                "existente",
                "faltante",
            ]
        )

    placeholders = ",".join("?" for _ in pedido_ids)
    query = f"""
        SELECT
            pedido_id,
            cliente,
            corte_id,
            cantidad,
            existente,
            faltante
        FROM pxs_activos_lineas
        WHERE pedido_id IN ({placeholders})
        ORDER BY corte_id ASC, pedido_id ASC
    """
    return pd.read_sql_query(query, conn, params=tuple(pedido_ids))


def aggregate_history_by_pedido_and_corte(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "pedido_id",
                "cliente",
                "corte_id",
                "cantidad_total",
                "existente_total",
                "faltante_total",
            ]
        )

    grouped = (
        df.groupby(["pedido_id", "corte_id"], dropna=False)
        .agg(
            cliente=("cliente", _first_non_empty),
            cantidad_total=("cantidad", "sum"),
            existente_total=("existente", "sum"),
            faltante_total=("faltante", "sum"),
        )
        .reset_index()
    )
    return grouped


def add_history_percentage(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["porcentaje_completado"] = out.apply(
        lambda row: compute_porcentaje(row.get("cantidad_total", 0.0), row.get("existente_total", 0.0)),
        axis=1,
    )
    return out


def attach_corte_timestamps(conn: sqlite3.Connection, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        for col in ["fecha_corte", "hora_corte", "fecha_hora_corte"]:
            out[col] = pd.Series(dtype="object")
        return out

    df_cortes = pd.read_sql_query(
        """
        SELECT id AS corte_id, fecha_corte, hora_corte
        FROM pxs_cortes
        """,
        conn,
    )
    out = df.merge(df_cortes, on="corte_id", how="left")
    out["fecha_hora_corte"] = (
        out["fecha_corte"].fillna("") + " " + out["hora_corte"].fillna("")
    ).str.strip()
    out["corte_label"] = out.apply(lambda r: f"{(r.get('fecha_hora_corte') or '').strip()} | C{int(r.get('corte_id'))}".strip(), axis=1)
    return out


def attach_program_context(conn: sqlite3.Connection, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        for col in ["semana", "fecha_produccion", "fecha_logistica", "observacion_inconveniente"]:
            out[col] = pd.Series(dtype="object")
        return out

    version_id = get_latest_program_version_id(conn)
    if version_id is None:
        out = df.copy()
        out["semana"] = None
        out["fecha_produccion"] = None
        out["fecha_logistica"] = None
        out["observacion_inconveniente"] = None
        return out

    programa = pd.read_sql_query(
        """
        SELECT
            pedido_id,
            cliente AS cliente_programa,
            semana,
            fecha_produccion,
            fecha_logistica,
            observacion_inconveniente
        FROM programa_pedidos
        WHERE version_id = ?
        """,
        conn,
        params=(version_id,),
    )
    if programa.empty:
        out = df.copy()
        out["semana"] = None
        out["fecha_produccion"] = None
        out["fecha_logistica"] = None
        out["observacion_inconveniente"] = None
        return out

    out = df.copy()
    out["pedido_key"] = out["pedido_id"].map(_pedido_key)
    programa["pedido_key"] = programa["pedido_id"].map(_pedido_key)
    programa = programa.dropna(subset=["pedido_key"]).sort_values(["pedido_key", "pedido_id"])
    programa = programa.drop_duplicates(subset=["pedido_key"], keep="first")
    out = out.merge(
        programa[["pedido_key", "semana", "fecha_produccion", "fecha_logistica", "observacion_inconveniente"]],
        on="pedido_key",
        how="left",
    )
    return out


def build_pedido_history(conn: sqlite3.Connection, pedido_ids: list[str]) -> pd.DataFrame:
    pedido_ids = [p for p in pedido_ids if p]
    if not pedido_ids:
        return _empty_history_df()

    raw = get_pedido_activos_history(conn, pedido_ids)
    if raw.empty:
        return _empty_history_df()

    grouped = aggregate_history_by_pedido_and_corte(raw)
    with_pct = add_history_percentage(grouped)
    with_cortes = attach_corte_timestamps(conn, with_pct)
    enriched = attach_program_context(conn, with_cortes)

    enriched = enriched[HISTORY_COLUMNS].copy()
    enriched = enriched.sort_values(["pedido_id", "fecha_corte", "hora_corte", "corte_id"], na_position="last").reset_index(drop=True)
    return enriched


def _first_non_empty(series: pd.Series) -> str | None:
    for value in series.tolist():
        if pd.notna(value) and str(value).strip() != "":
            return str(value).strip()
    return None
