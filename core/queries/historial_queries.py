from __future__ import annotations

import re
import pandas as pd

from core.transforms.pedido_history import build_pedido_history
from core.transforms.pedido_summary import build_latest_pedido_summary


def _extract_semana_num(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE"}:
        return None
    match = re.search(r"(\d+)", text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def search_available_pedidos(conn, text: str | None = None, limit: int = 200) -> pd.DataFrame:
    latest_df = build_latest_pedido_summary(conn)
    hist_df = pd.read_sql_query(
        """
        SELECT
            pedido_id,
            MAX(NULLIF(TRIM(cliente), '')) AS cliente_hist,
            COUNT(DISTINCT corte_id) AS cortes_hist,
            MAX(corte_id) AS ultimo_corte_id
        FROM pxs_activos_lineas
        WHERE NULLIF(TRIM(pedido_id), '') IS NOT NULL
        GROUP BY pedido_id
        """,
        conn,
    )

    if latest_df.empty and hist_df.empty:
        return pd.DataFrame(
            columns=[
                "pedido_id",
                "cliente",
                "semana",
                "fecha_produccion",
                "porcentaje_completado",
                "visible_en_ultimo_corte",
                "cortes_hist",
            ]
        )

    if latest_df.empty:
        latest_base = pd.DataFrame(columns=["pedido_id", "cliente", "semana", "fecha_produccion", "porcentaje_completado"])
    else:
        latest_base = latest_df.copy()
        latest_base["visible_en_ultimo_corte"] = 1
        keep_cols = [
            c for c in [
                "pedido_id",
                "cliente",
                "semana",
                "fecha_produccion",
                "porcentaje_completado",
                "visible_en_ultimo_corte",
            ] if c in latest_base.columns
        ]
        latest_base = latest_base[keep_cols].drop_duplicates(subset=["pedido_id"], keep="first")

    combined = hist_df.merge(latest_base, on="pedido_id", how="left")
    combined["cliente"] = combined.get("cliente").fillna(combined.get("cliente_hist")).fillna("")
    combined["semana"] = combined.get("semana")
    combined["fecha_produccion"] = combined.get("fecha_produccion")
    combined["porcentaje_completado"] = pd.to_numeric(combined.get("porcentaje_completado"), errors="coerce").fillna(0.0)
    combined["visible_en_ultimo_corte"] = pd.to_numeric(combined.get("visible_en_ultimo_corte"), errors="coerce").fillna(0).astype(int)
    combined["cortes_hist"] = pd.to_numeric(combined.get("cortes_hist"), errors="coerce").fillna(0).astype(int)

    if text:
        term = text.strip().lower()
        mask = (
            combined["pedido_id"].fillna("").str.lower().str.contains(term)
            | combined["cliente"].fillna("").str.lower().str.contains(term)
            | combined["semana"].fillna("").astype(str).str.lower().str.contains(term)
        )
        combined = combined[mask].copy()

    combined["semana_num"] = combined["semana"].map(_extract_semana_num)
    combined = combined.sort_values(
        by=["visible_en_ultimo_corte", "semana_num", "cliente", "pedido_id"],
        ascending=[False, True, True, True],
        na_position="last",
    )

    cols = [
        "pedido_id",
        "cliente",
        "semana",
        "fecha_produccion",
        "porcentaje_completado",
        "visible_en_ultimo_corte",
        "cortes_hist",
    ]
    return combined[cols].head(limit).reset_index(drop=True)


def get_current_pedido_lines(conn, pedido_id: str) -> pd.DataFrame:
    row = conn.execute(
        """
        SELECT id
        FROM pxs_cortes
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return pd.DataFrame(columns=["producto", "cantidad", "existente", "faltante", "porcentaje_linea"])

    corte_id = int(row_get(row, "id", 0))
    df = pd.read_sql_query(
        """
        SELECT
            producto,
            cantidad,
            existente,
            faltante
        FROM pxs_activos_lineas
        WHERE corte_id = ?
          AND pedido_id = ?
        ORDER BY faltante DESC, producto ASC
        """,
        conn,
        params=(corte_id, pedido_id),
    )
    if df.empty:
        df["porcentaje_linea"] = pd.Series(dtype=float)
        return df

    df["porcentaje_linea"] = df.apply(
        lambda row: round(max(0.0, min(100.0, (row["existente"] / row["cantidad"] * 100.0))) if row["cantidad"] > 0 else 0.0, 1),
        axis=1,
    )
    return df


def get_pedido_history_data(conn, pedido_ids: list[str]) -> pd.DataFrame:
    return build_pedido_history(conn, pedido_ids)
