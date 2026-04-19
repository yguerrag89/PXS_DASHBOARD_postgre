from __future__ import annotations

from typing import Any
import re

import pandas as pd
import sqlite3

from core.transforms.corte_compare import compare_last_two_cortes
from core.transforms.pedido_summary import build_latest_pedido_summary


RISK_ORDER = {"ROJO": 0, "AMARILLO": 1, "SIN_FECHA": 2, "VERDE": 3}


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


def add_semana_sort_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    semana_series = _series_or_default(out, "semana", None)
    out["semana_num"] = semana_series.map(_extract_semana_num)
    out["semana_display"] = _series_or_default(out, "semana_display", None)
    return out


def sort_semana_values(values: list[str]) -> list[str]:
    unique = []
    seen = set()
    for v in values:
        text = str(v).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return sorted(unique, key=lambda x: (_extract_semana_num(x) is None, _extract_semana_num(x) or 999999, x))


def get_panel_base(conn: sqlite3.Connection, semana_objetivo: str | None = None) -> pd.DataFrame:
    df = build_latest_pedido_summary(conn, semana_objetivo=semana_objetivo)
    if df.empty:
        return df
    df = add_semana_sort_columns(df)
    return _sort_operatively(df)


def get_pedidos_semana(df: pd.DataFrame, semana_objetivo: str | None) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if semana_objetivo is None:
        return df[df["es_semana_actual"] == 1].copy()
    return df[df["semana"].fillna("") == semana_objetivo].copy()




def filter_by_semanas(df: pd.DataFrame, semanas: list[str] | None) -> pd.DataFrame:
    if df.empty or not semanas:
        return df.copy()
    return df[df["semana"].fillna("").isin(semanas)].copy()


def get_pedidos_retrasados(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    return _sort_operatively(df[df["es_retrasado"] == 1].copy())


def get_top_comprometidos(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ordered = _sort_operatively(df)
    return ordered.head(top_n).copy()


def get_panel_metrics(df: pd.DataFrame, semana_objetivo: str | None = None) -> dict[str, Any]:
    """
    Devuelve métricas del dataframe recibido.

    Nota: el dataframe ya debe venir con los filtros que la pantalla quiera reflejar.
    El parámetro semana_objetivo se mantiene solo por compatibilidad.
    """
    if df.empty:
        return {
            "pedidos_activos": 0,
            "pedidos_visibles": 0,
            "pedidos_semana": 0,
            "pedidos_retrasados": 0,
            "pedidos_completos": 0,
            "riesgo_rojo": 0,
            "riesgo_amarillo": 0,
            "sin_programa": 0,
            "sin_fecha_produccion": 0,
        }

    pedidos_visibles = int(df["pedido_id"].nunique())
    return {
        "pedidos_activos": pedidos_visibles,
        "pedidos_visibles": pedidos_visibles,
        "pedidos_semana": pedidos_visibles,
        "pedidos_retrasados": int(df["es_retrasado"].sum()),
        "pedidos_completos": int((df["estado"] == "COMPLETO").sum()),
        "riesgo_rojo": int((df["riesgo"] == "ROJO").sum()),
        "riesgo_amarillo": int((df["riesgo"] == "AMARILLO").sum()),
        "sin_programa": int(df["sin_programa"].sum()) if "sin_programa" in df.columns else 0,
        "sin_fecha_produccion": int(df["sin_fecha_produccion"].sum()) if "sin_fecha_produccion" in df.columns else 0,
    }


def get_corte_movements(conn: sqlite3.Connection) -> dict[str, Any]:
    compare_df = compare_last_two_cortes(conn)
    if compare_df.empty:
        return {
            "compare_df": compare_df,
            "pedidos_con_avance": 0,
            "pedidos_completados_en_corte": 0,
            "pedidos_nuevos": 0,
            "pedidos_desaparecidos": 0,
            "pedidos_enviados_validados": 0,
            "sin_cambios": 0,
        }

    return {
        "compare_df": compare_df,
        "pedidos_con_avance": int(compare_df["avance"].sum()),
        "pedidos_completados_en_corte": int(compare_df["completo_en_corte"].sum()),
        "pedidos_nuevos": int(compare_df["nuevo_en_corte"].sum()),
        "pedidos_desaparecidos": int(compare_df["desaparecio_en_corte"].sum()),
        "pedidos_enviados_validados": int(compare_df["enviado_validado"].sum()),
        "sin_cambios": int(compare_df["sin_cambios"].sum()),
    }


def get_avance_chart_data(df: pd.DataFrame, metrica: str = "porcentaje_completado") -> pd.DataFrame:
    if df.empty:
        return df.copy()

    requested_cols = [
        "pedido_id",
        "cliente",
        "semana",
        "fecha_produccion",
        metrica,
        "estado",
        "riesgo",
        "es_retrasado",
        "porcentaje_completado",
    ]

    cols: list[str] = []
    for col in requested_cols:
        if col in df.columns and col not in cols:
            cols.append(col)

    out = df[cols].copy()
    out["pedido_cliente_label"] = out["pedido_id"].fillna("").astype(str) + " | " + out.get("cliente", pd.Series([""] * len(out), index=out.index)).fillna("").astype(str)

    # Normaliza la columna de métrica para que la vista la use siempre de forma consistente.
    if metrica in out.columns:
        out["metric_value"] = pd.to_numeric(out[metrica], errors="coerce").fillna(0)
    else:
        out["metric_value"] = 0.0

    return _sort_operatively(out)


def _series_or_default(df: pd.DataFrame, column: str, default_value) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default_value] * len(df), index=df.index)


def _sort_operatively(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()

    riesgo_series = _series_or_default(out, "riesgo", None)
    retrasado_series = _series_or_default(out, "es_retrasado", 0)
    porcentaje_series = _series_or_default(out, "porcentaje_completado", 0)
    fecha_prod_series = _series_or_default(out, "fecha_produccion", None)
    semana_series = _series_or_default(out, "semana", "")
    pedido_series = _series_or_default(out, "pedido_id", "")

    out["_risk_order"] = riesgo_series.map(RISK_ORDER).fillna(9)
    out["_retrasado_order"] = 1 - pd.to_numeric(retrasado_series, errors="coerce").fillna(0).astype(int)
    out["_pct_order"] = pd.to_numeric(porcentaje_series, errors="coerce").fillna(0)
    out["_fecha_prod_order"] = pd.to_datetime(fecha_prod_series, errors="coerce")
    out["_semana_num_order"] = semana_series.map(_extract_semana_num)
    out["_semana_order"] = semana_series.fillna("").astype(str)
    out["_pedido_order"] = pedido_series.fillna("").astype(str)

    out = out.sort_values(
        by=["_retrasado_order", "_risk_order", "_semana_num_order", "_fecha_prod_order", "_pct_order", "_semana_order", "_pedido_order"],
        ascending=[True, True, True, True, True, True, True],
        na_position="last",
    )
    return out.drop(
        columns=[
            "_risk_order",
            "_retrasado_order",
            "_pct_order",
            "_fecha_prod_order",
            "_semana_num_order",
            "_semana_order",
            "_pedido_order",
        ],
        errors="ignore",
    ).reset_index(drop=True)
