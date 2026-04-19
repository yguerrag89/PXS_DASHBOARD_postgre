from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from core.db import get_latest_corte_id, get_latest_program_version_id, get_previous_active_corte_id, row_get


@dataclass(frozen=True)
class PedidoSummaryConfig:
    semana_objetivo: str | None = None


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


def _read_activos_for_corte(conn, corte_id: int) -> pd.DataFrame:
    query = """
        SELECT
            pedido_id,
            cliente,
            producto,
            cantidad,
            existente,
            faltante
        FROM pxs_activos_lineas
        WHERE corte_id = ?
    """
    return pd.read_sql_query(query, conn, params=(corte_id,))


def _read_programa_vigente(conn, version_id: int) -> pd.DataFrame:
    query = """
        SELECT
            pedido_id,
            cliente,
            semana,
            fecha_produccion,
            fecha_logistica,
            observacion_inconveniente
        FROM programa_pedidos
        WHERE version_id = ?
    """
    return pd.read_sql_query(query, conn, params=(version_id,))


def _read_corte_header(conn, corte_id: int) -> dict:
    row = conn.execute(
        """
        SELECT id, fecha_corte, hora_corte
        FROM pxs_cortes
        WHERE id = ?
        """,
        (corte_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"No existe el corte_id={corte_id}")
    return {
        "corte_id": int(row_get(row, "id", 0)),
        "fecha_corte": row_get(row, "fecha_corte", 1),
        "hora_corte": row_get(row, "hora_corte", 2),
    }


def aggregate_activos_to_pedido(df_activos: pd.DataFrame) -> pd.DataFrame:
    if df_activos.empty:
        return pd.DataFrame(
            columns=[
                "pedido_id",
                "cliente",
                "cantidad_total",
                "existente_total",
                "faltante_total",
            ]
        )

    grouped = (
        df_activos.groupby("pedido_id", dropna=False)
        .agg(
            cliente=("cliente", lambda s: _first_non_empty(s)),
            cantidad_total=("cantidad", "sum"),
            existente_total=("existente", "sum"),
            faltante_total=("faltante", "sum"),
        )
        .reset_index()
    )
    return grouped


def _first_non_empty(series: pd.Series) -> Optional[str]:
    for value in series.tolist():
        if pd.notna(value) and str(value).strip() != "":
            return str(value).strip()
    return None


def merge_with_programa(df_resumen: pd.DataFrame, df_programa: pd.DataFrame) -> pd.DataFrame:
    merged = df_resumen.copy()
    merged["pedido_key"] = merged["pedido_id"].map(_pedido_key)

    if df_programa.empty:
        merged["cliente_programa"] = None
        merged["semana"] = None
        merged["fecha_produccion"] = None
        merged["fecha_logistica"] = None
        merged["observacion_inconveniente"] = None
        merged["sin_programa"] = 1
        return merged

    programa = df_programa.copy()
    programa["pedido_key"] = programa["pedido_id"].map(_pedido_key)
    programa = programa.dropna(subset=["pedido_key"]).sort_values(["pedido_key", "pedido_id"])
    programa_dedup = (
        programa.drop_duplicates(subset=["pedido_key"], keep="first")
        .rename(columns={"cliente": "cliente_programa"})
    )

    merged = merged.merge(
        programa_dedup[[
            "pedido_key",
            "pedido_id",
            "cliente_programa",
            "semana",
            "fecha_produccion",
            "fecha_logistica",
            "observacion_inconveniente",
        ]].rename(columns={"pedido_id": "pedido_id_programa"}),
        on="pedido_key",
        how="left",
    )
    merged["sin_programa"] = merged["pedido_id_programa"].isna().astype(int)
    return merged


def compute_porcentaje(cantidad_total: float, existente_total: float) -> float:
    if cantidad_total is None or cantidad_total <= 0:
        return 0.0
    pct = (existente_total / cantidad_total) * 100.0
    pct = max(0.0, min(100.0, pct))
    return round(pct, 1)


def _safe_to_date(value) -> object | None:
    """Convierte a datetime.date de forma segura. Devuelve None para NaT/NaN/vacíos."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    text = str(value).strip()
    if text == "" or text.upper() == "NAT":
        return None
    try:
        dt = pd.to_datetime(value, errors="coerce")
    except Exception:
        return None
    if pd.isna(dt):
        return None
    return dt.date()


def compute_retraso(fecha_produccion: str | None, fecha_corte: str) -> tuple[int, int]:
    fp = _safe_to_date(fecha_produccion)
    fc = _safe_to_date(fecha_corte)
    if fp is None or fc is None:
        return 0, 1
    return (1 if fp < fc else 0, 0)


def compute_riesgo(fecha_produccion: str | None, fecha_logistica: str | None, fecha_corte: str) -> str:
    fc = _safe_to_date(fecha_corte)
    if fc is None:
        return "SIN_FECHA"

    fp = _safe_to_date(fecha_produccion)
    fl = _safe_to_date(fecha_logistica)

    if fp is None and fl is None:
        return "SIN_FECHA"

    if (fp is not None and fp < fc) or (fl is not None and fl < fc):
        return "ROJO"

    tomorrow = fc + pd.Timedelta(days=1)
    if (fp is not None and fp == tomorrow) or (fl is not None and fl == tomorrow):
        return "AMARILLO"

    return "VERDE"


def compute_estado_principal_base(faltante_total: float) -> str:
    return "COMPLETO" if float(faltante_total or 0) <= 0 else "ACTIVO"


def add_semana_flags(df: pd.DataFrame, semana_objetivo: str | None) -> pd.DataFrame:
    out = df.copy()
    if semana_objetivo is None:
        out["es_semana_actual"] = 0
    else:
        out["es_semana_actual"] = (out["semana"].fillna("") == semana_objetivo).astype(int)
    return out


def classify_progress_with_previous(conn, df_summary: pd.DataFrame, corte_id: int) -> pd.DataFrame:
    out = df_summary.copy()
    out["tuvo_avance"] = 0
    out["estado"] = out["estado_principal_base"]

    previous_corte_id = get_previous_active_corte_id(conn, corte_id)
    if previous_corte_id is None:
        out.loc[out["estado_principal_base"] == "ACTIVO", "estado"] = "SIN_AVANCE"
        return out

    prev_activos = _read_activos_for_corte(conn, previous_corte_id)
    prev_summary = aggregate_activos_to_pedido(prev_activos)
    prev_summary = prev_summary[["pedido_id", "existente_total", "faltante_total"]].rename(
        columns={
            "existente_total": "existente_total_prev",
            "faltante_total": "faltante_total_prev",
        }
    )

    out = out.merge(prev_summary, on="pedido_id", how="left")
    out["tuvo_avance"] = (
        (out["existente_total"] > out["existente_total_prev"].fillna(-1e12))
        & (out["faltante_total"] < out["faltante_total_prev"].fillna(1e12))
        & (out["estado_principal_base"] != "COMPLETO")
    ).astype(int)

    out.loc[(out["estado_principal_base"] == "ACTIVO") & (out["tuvo_avance"] == 1), "estado"] = "EN_PROCESO"
    out.loc[(out["estado_principal_base"] == "ACTIVO") & (out["tuvo_avance"] == 0), "estado"] = "SIN_AVANCE"
    return out.drop(columns=["existente_total_prev", "faltante_total_prev"])


def add_operational_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["etiqueta_atrasado"] = out["es_retrasado"].astype(int)
    out["etiqueta_riesgo"] = out["riesgo"]
    out["fecha_produccion_display"] = out["fecha_produccion"].fillna("SIN_FECHA")
    out["semana_display"] = out["semana"].fillna("SIN_PROGRAMA")
    return out


def build_pedido_summary_for_corte(
    conn,
    corte_id: int,
    *,
    semana_objetivo: str | None = None,
) -> pd.DataFrame:
    corte_meta = _read_corte_header(conn, corte_id)
    activos = _read_activos_for_corte(conn, corte_id)
    resumen = aggregate_activos_to_pedido(activos)

    version_id = get_latest_program_version_id(conn)
    programa = _read_programa_vigente(conn, version_id) if version_id is not None else pd.DataFrame()

    merged = merge_with_programa(resumen, programa)
    merged["porcentaje_completado"] = merged.apply(
        lambda row: compute_porcentaje(row["cantidad_total"], row["existente_total"]), axis=1
    )

    retraso_vals = merged["fecha_produccion"].map(lambda x: compute_retraso(x, corte_meta["fecha_corte"]))
    merged["es_retrasado"] = [int(v[0]) for v in retraso_vals]
    merged["sin_fecha_produccion"] = [int(v[1]) for v in retraso_vals]
    merged["riesgo"] = merged.apply(
        lambda row: compute_riesgo(row.get("fecha_produccion"), row.get("fecha_logistica"), corte_meta["fecha_corte"]),
        axis=1,
    )
    merged["estado_principal_base"] = merged["faltante_total"].map(compute_estado_principal_base)
    merged["fecha_corte"] = corte_meta["fecha_corte"]
    merged["hora_corte"] = corte_meta["hora_corte"]
    merged["corte_id"] = corte_meta["corte_id"]
    merged["corte_label"] = f"{corte_meta['fecha_corte']} {corte_meta['hora_corte']} | C{corte_meta['corte_id']}"

    merged = add_semana_flags(merged, semana_objetivo)
    merged = classify_progress_with_previous(conn, merged, corte_id)
    merged = add_operational_flags(merged)

    ordered_cols = [
        "pedido_id",
        "pedido_key",
        "pedido_id_programa",
        "cliente",
        "cliente_programa",
        "semana",
        "fecha_produccion",
        "fecha_logistica",
        "observacion_inconveniente",
        "cantidad_total",
        "existente_total",
        "faltante_total",
        "porcentaje_completado",
        "estado_principal_base",
        "estado",
        "riesgo",
        "es_retrasado",
        "es_semana_actual",
        "sin_programa",
        "sin_fecha_produccion",
        "tuvo_avance",
        "fecha_corte",
        "hora_corte",
        "corte_id",
        "corte_label",
        "etiqueta_atrasado",
        "etiqueta_riesgo",
        "fecha_produccion_display",
        "semana_display",
    ]
    existing_cols = [c for c in ordered_cols if c in merged.columns]
    return merged[existing_cols].sort_values(
        by=["es_retrasado", "riesgo", "porcentaje_completado", "fecha_produccion_display", "pedido_id"],
        ascending=[False, True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)


def build_latest_pedido_summary(conn: sqlite3.Connection, *, semana_objetivo: str | None = None) -> pd.DataFrame:
    corte_id = get_latest_corte_id(conn)
    if corte_id is None:
        return pd.DataFrame(
            columns=[
                "pedido_id", "cliente", "semana", "fecha_produccion", "fecha_logistica",
                "observacion_inconveniente", "cantidad_total", "existente_total", "faltante_total",
                "porcentaje_completado", "estado", "riesgo", "es_retrasado", "es_semana_actual",
                "sin_programa", "sin_fecha_produccion", "fecha_corte", "hora_corte", "corte_id",
            ]
        )
    return build_pedido_summary_for_corte(conn, corte_id, semana_objetivo=semana_objetivo)
