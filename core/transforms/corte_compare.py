from __future__ import annotations

import pandas as pd
import sqlite3

from core.db import get_latest_corte_id, get_previous_active_corte_id, get_previous_corte_id
from core.transforms.pedido_summary import aggregate_activos_to_pedido


COMPARE_COLUMNS = [
    "pedido_id",
    "cliente_actual",
    "cliente_anterior",
    "existente_anterior",
    "existente_actual",
    "faltante_anterior",
    "faltante_actual",
    "delta_existente",
    "delta_faltante",
    "avance",
    "completo_en_corte",
    "nuevo_en_corte",
    "desaparecio_en_corte",
    "enviado_validado",
    "cantidad_enviada_corte",
    "sin_cambios",
]


def _empty_compare_df() -> pd.DataFrame:
    return pd.DataFrame(columns=COMPARE_COLUMNS)


def get_last_two_cortes(conn: sqlite3.Connection) -> tuple[int | None, int | None]:
    return get_latest_corte_id(conn), get_previous_corte_id(conn)


def _read_activos_for_corte(conn: sqlite3.Connection, corte_id: int) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT
            pedido_id,
            cliente,
            cantidad,
            existente,
            faltante
        FROM pxs_activos_lineas
        WHERE corte_id = ?
        """,
        conn,
        params=(corte_id,),
    )


def build_pedido_summary_for_corte(conn: sqlite3.Connection, corte_id: int) -> pd.DataFrame:
    activos = _read_activos_for_corte(conn, corte_id)
    if activos.empty:
        return pd.DataFrame(columns=["pedido_id", "cliente", "cantidad_total", "existente_total", "faltante_total"])
    return aggregate_activos_to_pedido(activos)


def compare_two_summaries(df_prev: pd.DataFrame, df_curr: pd.DataFrame) -> pd.DataFrame:
    if df_prev.empty and df_curr.empty:
        return _empty_compare_df()

    prev = df_prev.rename(
        columns={
            "cliente": "cliente_anterior",
            "existente_total": "existente_anterior",
            "faltante_total": "faltante_anterior",
            "cantidad_total": "cantidad_anterior",
        }
    )
    curr = df_curr.rename(
        columns={
            "cliente": "cliente_actual",
            "existente_total": "existente_actual",
            "faltante_total": "faltante_actual",
            "cantidad_total": "cantidad_actual",
        }
    )

    merged = prev.merge(curr, on="pedido_id", how="outer")
    for col in ["existente_anterior", "faltante_anterior", "existente_actual", "faltante_actual"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)

    merged["delta_existente"] = merged["existente_actual"] - merged["existente_anterior"]
    merged["delta_faltante"] = merged["faltante_actual"] - merged["faltante_anterior"]

    merged["avance"] = (
        (merged["existente_actual"] > merged["existente_anterior"])
        & (merged["faltante_actual"] < merged["faltante_anterior"])
    ).astype(int)

    merged["completo_en_corte"] = (
        (merged["faltante_anterior"] > 0)
        & (merged["faltante_actual"] <= 0)
        & merged["cliente_actual"].notna()
    ).astype(int)

    merged["nuevo_en_corte"] = (
        merged["cliente_anterior"].isna() & merged["cliente_actual"].notna()
    ).astype(int)

    merged["desaparecio_en_corte"] = (
        merged["cliente_anterior"].notna() & merged["cliente_actual"].isna()
    ).astype(int)

    merged["sin_cambios"] = (
        (merged["delta_existente"] == 0)
        & (merged["delta_faltante"] == 0)
        & (merged["nuevo_en_corte"] == 0)
        & (merged["desaparecio_en_corte"] == 0)
    ).astype(int)

    merged["enviado_validado"] = 0
    merged["cantidad_enviada_corte"] = 0.0

    for col in COMPARE_COLUMNS:
        if col not in merged.columns:
            merged[col] = None

    return merged[COMPARE_COLUMNS].copy().sort_values(["desaparecio_en_corte", "avance", "pedido_id"], ascending=[False, False, True]).reset_index(drop=True)


def validate_disappeared_with_enviados(conn: sqlite3.Connection, corte_actual_id: int, compare_df: pd.DataFrame) -> pd.DataFrame:
    if compare_df.empty:
        return compare_df.copy()

    disappeared = compare_df.loc[compare_df["desaparecio_en_corte"] == 1, "pedido_id"].dropna().tolist()
    if not disappeared:
        return compare_df.copy()

    placeholders = ",".join("?" for _ in disappeared)
    query = f"""
        SELECT
            pedido_id,
            SUM(COALESCE(cantidad_enviada, 0)) AS cantidad_enviada_corte
        FROM pxs_enviados_lineas
        WHERE corte_id = ?
          AND pedido_id IN ({placeholders})
        GROUP BY pedido_id
    """
    params = (corte_actual_id, *disappeared)
    enviados = pd.read_sql_query(query, conn, params=params)

    out = compare_df.copy()
    if enviados.empty:
        out["enviado_validado"] = 0
        out["cantidad_enviada_corte"] = 0.0
        return out

    enviados["cantidad_enviada_corte"] = pd.to_numeric(enviados["cantidad_enviada_corte"], errors="coerce").fillna(0.0)
    out = out.merge(enviados, on="pedido_id", how="left", suffixes=("", "_y"))
    cantidad_enviada = pd.to_numeric(out.get("cantidad_enviada_corte_y"), errors="coerce").fillna(0.0)
    out["cantidad_enviada_corte"] = cantidad_enviada
    out["enviado_validado"] = (out["cantidad_enviada_corte"] > 0).astype(int)
    return out.drop(columns=["cantidad_enviada_corte_y"], errors="ignore")


def compare_selected_cortes(conn: sqlite3.Connection, corte_actual_id: int | None, corte_anterior_id: int | None) -> pd.DataFrame:
    if corte_actual_id is None or corte_anterior_id is None or int(corte_actual_id) == int(corte_anterior_id):
        return _empty_compare_df()

    df_prev = build_pedido_summary_for_corte(conn, int(corte_anterior_id))
    df_curr = build_pedido_summary_for_corte(conn, int(corte_actual_id))
    compared = compare_two_summaries(df_prev, df_curr)
    compared = validate_disappeared_with_enviados(conn, int(corte_actual_id), compared)
    return compared


def compare_last_two_cortes(conn: sqlite3.Connection) -> pd.DataFrame:
    corte_actual_id, corte_anterior_id = get_last_two_cortes(conn)
    return compare_selected_cortes(conn, corte_actual_id, corte_anterior_id)
