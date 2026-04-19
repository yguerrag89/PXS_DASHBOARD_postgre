from __future__ import annotations

from typing import Any
import re

import pandas as pd

from core.db import get_latest_corte_id, get_previous_active_corte_id, row_get
from core.transforms.corte_compare import compare_selected_cortes
from core.transforms.pedido_summary import build_pedido_summary_for_corte


REPORT_EMPTY_TABLES = {
    "monitor": [
        "group_reporte",
        "group_reporte_display",
        "pedido_id",
        "cliente",
        "semana",
        "semana_display",
        "semana_num",
        "fecha_produccion",
        "fecha_logistica",
        "fecha_produccion_display",
        "fecha_logistica_display",
        "cantidad_total",
        "existente_antes",
        "existente_total",
        "delta_existente",
        "pct_antes",
        "porcentaje_completado",
        "faltante_total",
        "estado",
        "riesgo",
        "observacion_inconveniente",
        "con_avance",
        "sin_avance",
        "completo",
        "desaparecio_en_corte",
        "enviado_validado",
        "es_enviado_periodo",
    ],
    "cobertura": [
        "group_reporte",
        "group_reporte_display",
        "semana_display",
        "producto_display",
        "cliente",
        "pedido_id",
        "existente_antes_linea",
        "existente_despues_linea",
        "incremento_observado",
        "cantidad_linea_actual",
        "pct_linea_despues",
        "pct_pedido_cubierto_por_cambio",
        "es_enviado_periodo",
    ],
}

GROUP_OBJECTIVE = "SEMANA_OBJETIVO"
GROUP_BACKLOG = "ARRASTRE_PENDIENTE"
GROUP_ALL = "ALCANCE_GENERAL"
GROUP_DISPLAY = {
    GROUP_OBJECTIVE: "Semana objetivo",
    GROUP_BACKLOG: "Arrastre pendiente",
    GROUP_ALL: "Universo reportado",
}

STATE_ORDER = {"ENVIADO": 0, "CON_AVANCE": 1, "EN_PROCESO": 2, "SIN_AVANCE": 3, "COMPLETO": 4}


def _empty_df(kind: str) -> pd.DataFrame:
    return pd.DataFrame(columns=REPORT_EMPTY_TABLES[kind])


def _safe_float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return 0.0
    if pd.isna(out):
        return 0.0
    return out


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


def _weighted_completion(existente_series: pd.Series, cantidad_series: pd.Series) -> float:
    cantidad = pd.to_numeric(cantidad_series, errors="coerce").fillna(0).sum()
    if cantidad <= 0:
        return 0.0
    existente = pd.to_numeric(existente_series, errors="coerce").fillna(0).sum()
    return round(max(0.0, min(100.0, (existente / cantidad) * 100.0)), 1)


def _read_corte_meta(conn, corte_id: int | None) -> dict[str, Any] | None:
    if corte_id is None:
        return None
    row = conn.execute(
        """
        SELECT id, nombre_archivo, fecha_corte, hora_corte, fecha_carga,
               COALESCE(is_active, 1) AS is_active,
               inactive_reason,
               inactive_at
        FROM pxs_cortes
        WHERE id = ?
        """,
        (corte_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row_get(row, "id", 0)),
        "nombre_archivo": row_get(row, "nombre_archivo", 1),
        "fecha_corte": row_get(row, "fecha_corte", 2),
        "hora_corte": row_get(row, "hora_corte", 3),
        "fecha_carga": row_get(row, "fecha_carga", 4),
        "is_active": int(row_get(row, "is_active", 5, 1)),
        "inactive_reason": row_get(row, "inactive_reason", 6),
        "inactive_at": row_get(row, "inactive_at", 7),
    }


def _build_cut_labels(latest_meta: dict[str, Any] | None, previous_meta: dict[str, Any] | None) -> dict[str, str | None]:
    latest_label = None
    previous_label = None
    compare_label = None
    if latest_meta is not None:
        latest_label = f"{latest_meta.get('fecha_corte', '')} {latest_meta.get('hora_corte', '')} | C{latest_meta.get('id')}".strip()
    if previous_meta is not None:
        previous_label = f"{previous_meta.get('fecha_corte', '')} {previous_meta.get('hora_corte', '')} | C{previous_meta.get('id')}".strip()
    if latest_label and previous_label:
        compare_label = f"{previous_label} → {latest_label}"
    elif latest_label:
        compare_label = latest_label
    return {"latest_label": latest_label, "previous_label": previous_label, "compare_label": compare_label}


def _sort_monitor(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["_group_order"] = out["group_reporte"].map({GROUP_OBJECTIVE: 0, GROUP_BACKLOG: 1}).fillna(9)
    out["_state_order"] = out["estado"].map(STATE_ORDER).fillna(9)
    out["_faltante"] = pd.to_numeric(out["faltante_total"], errors="coerce").fillna(0)
    out["_pct"] = pd.to_numeric(out["porcentaje_completado"], errors="coerce").fillna(0)
    out["_pedido"] = out["pedido_id"].fillna("").astype(str)
    out = out.sort_values(
        by=["_group_order", "_state_order", "_faltante", "_pct", "semana_num", "_pedido"],
        ascending=[True, True, False, True, True, True],
        na_position="last",
    )
    return out.drop(columns=["_group_order", "_state_order", "_faltante", "_pct", "_pedido"], errors="ignore").reset_index(drop=True)


def _build_report_scope(
    panel_all: pd.DataFrame,
    *,
    semana_objetivo: str | None,
    include_backlog: bool,
    max_weeks_back: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str]:
    if panel_all.empty:
        empty = _empty_df("monitor")
        return empty, empty, empty, "Sin información", "Sin pedidos para reportar"

    base = panel_all.copy()
    base["semana_display"] = base.get("semana_display", base.get("semana")).fillna("SIN_PROGRAMA")
    base["semana_num"] = base.get("semana_num", base.get("semana").map(_extract_semana_num))
    base["faltante_total"] = pd.to_numeric(base.get("faltante_total"), errors="coerce").fillna(0)

    if not semana_objetivo:
        out = base.copy()
        out["group_reporte"] = GROUP_ALL
        out["group_reporte_display"] = GROUP_DISPLAY[GROUP_ALL]
        return out, out.copy(), _empty_df("monitor"), "Todas las semanas", "Alcance general sin semana objetivo"

    target_num = _extract_semana_num(semana_objetivo)
    objetivo = base[base["semana"].fillna("") == semana_objetivo].copy()
    objetivo["group_reporte"] = GROUP_OBJECTIVE
    objetivo["group_reporte_display"] = GROUP_DISPLAY[GROUP_OBJECTIVE]

    arrastre = base.iloc[0:0].copy()
    if include_backlog and target_num is not None:
        arrastre_mask = base["semana_num"].notna() & (base["semana_num"] < target_num) & (base["faltante_total"] > 0)
        if max_weeks_back is not None:
            arrastre_mask &= base["semana_num"] >= (target_num - max_weeks_back)
        arrastre = base[arrastre_mask].copy()
        arrastre["group_reporte"] = GROUP_BACKLOG
        arrastre["group_reporte_display"] = GROUP_DISPLAY[GROUP_BACKLOG]

    report_scope = pd.concat([objetivo, arrastre], ignore_index=True)
    if report_scope.empty:
        report_scope = objetivo.copy()

    scope_parts = [f"Semana objetivo: {semana_objetivo}"]
    if include_backlog:
        back_txt = "todas las semanas previas" if max_weeks_back is None else f"hasta {max_weeks_back} semana(s) hacia atrás"
        scope_parts.append(f"arrastre pendiente incluido ({back_txt})")
    else:
        scope_parts.append("sin arrastre pendiente")

    return report_scope, objetivo, arrastre, " | ".join(scope_parts), "; ".join(scope_parts)

def _append_sent_orders_from_previous_scope(
    current_scope: pd.DataFrame,
    previous_panel_all: pd.DataFrame,
    compare_df: pd.DataFrame,
    *,
    semana_objetivo: str | None,
    include_backlog: bool,
) -> pd.DataFrame:
    if previous_panel_all.empty or compare_df.empty:
        return current_scope.copy()

    enviados_ids = (
        compare_df.loc[
            (pd.to_numeric(compare_df.get("desaparecio_en_corte"), errors="coerce").fillna(0) == 1)
            & (pd.to_numeric(compare_df.get("enviado_validado"), errors="coerce").fillna(0) == 1),
            "pedido_id",
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if not enviados_ids:
        return current_scope.copy()

    prev_sent = previous_panel_all[previous_panel_all["pedido_id"].astype(str).isin(enviados_ids)].copy()
    if prev_sent.empty:
        return current_scope.copy()

    existing_ids = set(current_scope["pedido_id"].dropna().astype(str).tolist()) if not current_scope.empty else set()
    prev_sent = prev_sent[~prev_sent["pedido_id"].astype(str).isin(existing_ids)].copy()
    if prev_sent.empty:
        return current_scope.copy()

    if semana_objetivo:
        prev_sent["group_reporte"] = GROUP_BACKLOG
        prev_sent["group_reporte_display"] = GROUP_DISPLAY[GROUP_BACKLOG]
        prev_sent.loc[prev_sent["semana"].fillna("") == semana_objetivo, "group_reporte"] = GROUP_OBJECTIVE
        prev_sent.loc[prev_sent["semana"].fillna("") == semana_objetivo, "group_reporte_display"] = GROUP_DISPLAY[GROUP_OBJECTIVE]
        if not include_backlog:
            prev_sent["group_reporte"] = GROUP_ALL
            prev_sent["group_reporte_display"] = GROUP_DISPLAY[GROUP_ALL]
    else:
        prev_sent["group_reporte"] = GROUP_ALL
        prev_sent["group_reporte_display"] = GROUP_DISPLAY[GROUP_ALL]

    combined = pd.concat([current_scope, prev_sent], ignore_index=True)
    return combined.reset_index(drop=True)



def _merge_scope_with_compare(panel_scope: pd.DataFrame, compare_df: pd.DataFrame) -> pd.DataFrame:
    if panel_scope.empty:
        return _empty_df("monitor")

    compare_cols = [
        "pedido_id",
        "existente_anterior",
        "existente_actual",
        "faltante_anterior",
        "faltante_actual",
        "delta_existente",
        "delta_faltante",
        "avance",
        "completo_en_corte",
        "nuevo_en_corte",
        "sin_cambios",
        "desaparecio_en_corte",
        "enviado_validado",
        "cantidad_enviada_corte",
    ]
    compare_use = compare_df.reindex(columns=compare_cols).copy() if not compare_df.empty else pd.DataFrame(columns=compare_cols)
    monitor = panel_scope.merge(compare_use, on="pedido_id", how="left")

    monitor["cantidad_total"] = pd.to_numeric(monitor.get("cantidad_total"), errors="coerce").fillna(0)
    monitor["existente_total"] = pd.to_numeric(monitor.get("existente_total"), errors="coerce").fillna(0)
    monitor["faltante_total"] = pd.to_numeric(monitor.get("faltante_total"), errors="coerce").fillna(0)
    monitor["existente_antes"] = pd.to_numeric(monitor.get("existente_anterior"), errors="coerce")
    monitor["existente_antes"] = monitor["existente_antes"].fillna(monitor["existente_total"])
    monitor["cantidad_enviada_corte"] = pd.to_numeric(monitor.get("cantidad_enviada_corte"), errors="coerce").fillna(0)
    monitor["desaparecio_en_corte"] = pd.to_numeric(monitor.get("desaparecio_en_corte"), errors="coerce").fillna(0).astype(int)
    monitor["enviado_validado"] = pd.to_numeric(monitor.get("enviado_validado"), errors="coerce").fillna(0).astype(int)
    monitor["es_enviado_periodo"] = ((monitor["desaparecio_en_corte"] == 1) & (monitor["enviado_validado"] == 1)).astype(int)

    sent_mask = monitor["es_enviado_periodo"] == 1
    if sent_mask.any():
        monitor.loc[sent_mask, "existente_total"] = monitor.loc[sent_mask, "cantidad_total"]
        monitor.loc[sent_mask, "faltante_total"] = 0.0

    monitor["delta_existente"] = (monitor["existente_total"] - monitor["existente_antes"]).fillna(0).round(1)
    monitor["pct_antes"] = monitor.apply(
        lambda row: round(max(0.0, min(100.0, (row["existente_antes"] / row["cantidad_total"] * 100.0))) if row["cantidad_total"] > 0 else 0.0, 1),
        axis=1,
    )
    monitor["porcentaje_completado"] = monitor.apply(
        lambda row: round(max(0.0, min(100.0, (row["existente_total"] / row["cantidad_total"] * 100.0))) if row["cantidad_total"] > 0 else 0.0, 1),
        axis=1,
    )
    monitor["semana_num"] = monitor.get("semana_num", monitor.get("semana").map(_extract_semana_num))
    monitor["semana_display"] = monitor.get("semana_display", monitor.get("semana")).fillna("SIN_PROGRAMA")
    monitor["fecha_produccion_display"] = monitor.get("fecha_produccion").fillna("SIN_FECHA")
    monitor["fecha_logistica_display"] = monitor.get("fecha_logistica").fillna("SIN_FECHA")

    monitor["completo"] = ((monitor["faltante_total"] <= 0) | (monitor["porcentaje_completado"] >= 100)).astype(int)
    monitor["con_avance"] = ((monitor["delta_existente"] > 0) | sent_mask).astype(int)
    monitor["sin_avance"] = ((monitor["delta_existente"] <= 0) & (monitor["completo"] == 0) & (~sent_mask)).astype(int)
    sin_fecha = monitor.get("sin_fecha_produccion", pd.Series([0] * len(monitor), index=monitor.index)).fillna(0).astype(int)

    monitor["estado"] = "EN_PROCESO"
    monitor.loc[monitor["completo"] == 1, "estado"] = "COMPLETO"
    monitor.loc[(monitor["completo"] == 0) & (monitor["con_avance"] == 1), "estado"] = "CON_AVANCE"
    monitor.loc[(monitor["completo"] == 0) & (monitor["con_avance"] == 0) & (monitor["existente_total"] <= 0), "estado"] = "SIN_AVANCE"
    monitor.loc[(monitor["completo"] == 0) & (monitor["con_avance"] == 0) & (monitor["existente_total"] > 0), "estado"] = "EN_PROCESO"
    monitor.loc[sent_mask, "estado"] = "ENVIADO"

    observ = monitor.get("observacion_inconveniente", pd.Series([""] * len(monitor), index=monitor.index)).fillna("").astype(str)
    monitor["observacion_inconveniente"] = observ
    monitor["observacion_operativa"] = "Pendiente con cobertura parcial"
    monitor.loc[monitor["completo"] == 1, "observacion_operativa"] = "Completo en el corte actual"
    monitor.loc[(monitor["completo"] == 0) & (monitor["con_avance"] == 1), "observacion_operativa"] = "Avance parcial en esta entrada"
    monitor.loc[(monitor["completo"] == 0) & (monitor["con_avance"] == 0) & (monitor["existente_total"] <= 0), "observacion_operativa"] = "Sin avance en esta entrada"
    monitor.loc[(monitor["completo"] == 0) & (sin_fecha == 1), "observacion_operativa"] = "Pendiente sin fecha"
    monitor.loc[(monitor["completo"] == 0) & observ.str.strip().ne(""), "observacion_operativa"] = observ.str.strip()
    monitor.loc[sent_mask, "observacion_operativa"] = "Enviado en el periodo reportado"

    monitor = _sort_monitor(monitor)
    return monitor


def _read_lineas_for_corte(conn, corte_id: int | None) -> pd.DataFrame:
    if corte_id is None:
        return pd.DataFrame(columns=["pedido_id", "cliente", "producto", "raw_descripcion", "cantidad", "existente", "faltante"])
    return pd.read_sql_query(
        """
        SELECT pedido_id, cliente, producto, raw_descripcion, cantidad, existente, faltante
        FROM pxs_activos_lineas
        WHERE corte_id = ?
        """,
        conn,
        params=(corte_id,),
    )


def _group_lineas(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["pedido_id", "cliente", "producto_key", "producto_display", "cantidad", "existente", "faltante"])
    out = df.copy()
    out["producto_key"] = out["raw_descripcion"].fillna(out["producto"]).fillna("SIN_PRODUCTO").astype(str).str.strip()
    out["producto_display"] = out["raw_descripcion"].fillna(out["producto"]).fillna("SIN_PRODUCTO").astype(str).str.strip()
    return (
        out.groupby(["pedido_id", "cliente", "producto_key", "producto_display"], dropna=False)
        .agg(cantidad=("cantidad", "sum"), existente=("existente", "sum"), faltante=("faltante", "sum"))
        .reset_index()
    )


def _build_cobertura_observada(
    conn,
    latest_corte_id: int | None,
    previous_corte_id: int | None,
    monitor_scope: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if monitor_scope.empty or latest_corte_id is None or previous_corte_id is None:
        empty_client = pd.DataFrame(columns=["cliente", "group_reporte", "group_reporte_display", "incremento_observado", "pedidos_con_avance", "productos_con_avance"])
        return _empty_df("cobertura"), empty_client

    curr = _group_lineas(_read_lineas_for_corte(conn, latest_corte_id))
    prev = _group_lineas(_read_lineas_for_corte(conn, previous_corte_id))

    prev = prev.rename(columns={"cantidad": "cantidad_prev", "existente": "existente_prev", "faltante": "faltante_prev", "cliente": "cliente_prev", "producto_display": "producto_display_prev"})
    curr = curr.rename(columns={"cantidad": "cantidad_curr", "existente": "existente_curr", "faltante": "faltante_curr", "cliente": "cliente_curr", "producto_display": "producto_display_curr"})

    merged = prev.merge(curr, on=["pedido_id", "producto_key"], how="outer")
    merged["cliente"] = merged["cliente_curr"].fillna(merged["cliente_prev"])
    merged["producto_display"] = merged["producto_display_curr"].fillna(merged["producto_display_prev"]).fillna(merged["producto_key"])
    merged["cantidad_linea_actual"] = pd.to_numeric(merged.get("cantidad_curr"), errors="coerce").fillna(0)
    merged["existente_antes_linea"] = pd.to_numeric(merged.get("existente_prev"), errors="coerce").fillna(0)
    merged["existente_despues_linea"] = pd.to_numeric(merged.get("existente_curr"), errors="coerce").fillna(0)
    merged["incremento_observado"] = merged["existente_despues_linea"] - merged["existente_antes_linea"]
    merged = merged[merged["incremento_observado"] != 0].copy()
    if merged.empty:
        empty_client = pd.DataFrame(columns=["cliente", "group_reporte", "group_reporte_display", "incremento_observado", "pedidos_con_avance", "productos_con_avance"])
        return _empty_df("cobertura"), empty_client

    merged = merged.merge(
        monitor_scope[["pedido_id", "cantidad_total", "semana_display", "group_reporte", "group_reporte_display", "es_enviado_periodo"]],
        on="pedido_id",
        how="inner",
    )
    if merged.empty:
        empty_client = pd.DataFrame(columns=["cliente", "group_reporte", "group_reporte_display", "incremento_observado", "pedidos_con_avance", "productos_con_avance"])
        return _empty_df("cobertura"), empty_client

    merged["pct_linea_despues"] = merged.apply(
        lambda row: round(max(0.0, min(100.0, (row["existente_despues_linea"] / row["cantidad_linea_actual"] * 100.0))) if row["cantidad_linea_actual"] > 0 else 0.0, 1),
        axis=1,
    )
    merged["pct_pedido_cubierto_por_cambio"] = merged.apply(
        lambda row: round(max(0.0, min(100.0, (row["incremento_observado"] / row["cantidad_total"] * 100.0))) if _safe_float(row["cantidad_total"]) > 0 else 0.0, 1),
        axis=1,
    )
    merged["abs_cambio_observado"] = pd.to_numeric(merged["incremento_observado"], errors="coerce").fillna(0).abs()
    merged = merged.sort_values(
        by=["group_reporte", "pedido_id", "abs_cambio_observado", "cliente", "producto_display"],
        ascending=[True, True, False, True, True],
    ).reset_index(drop=True)

    by_client = (
        merged.groupby(["group_reporte", "group_reporte_display", "cliente"], dropna=False)
        .agg(
            incremento_observado=("incremento_observado", "sum"),
            pedidos_con_avance=("pedido_id", "nunique"),
            productos_con_avance=("producto_display", "nunique"),
            es_enviado_periodo=("es_enviado_periodo", "max"),
        )
        .reset_index()
        .sort_values(["group_reporte", "incremento_observado", "cliente"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    return merged, by_client


def _build_scope_metrics(monitor_df: pd.DataFrame) -> dict[str, Any]:
    if monitor_df.empty:
        return {
            "pedidos_en_alcance": 0,
            "clientes_en_alcance": 0,
            "completamiento_ponderado_antes": 0.0,
            "completamiento_ponderado_despues": 0.0,
            "avance_pp": 0.0,
            "pedidos_completos": 0,
            "pedidos_con_avance": 0,
            "pedidos_sin_avance": 0,
            "pedidos_enviados_periodo": 0,
            "faltante_total": 0.0,
        }

    before_pct = _weighted_completion(monitor_df["existente_antes"], monitor_df["cantidad_total"])
    after_pct = _weighted_completion(monitor_df["existente_total"], monitor_df["cantidad_total"])
    return {
        "pedidos_en_alcance": int(monitor_df["pedido_id"].nunique()),
        "clientes_en_alcance": int(monitor_df["cliente"].fillna("SIN_CLIENTE").nunique()),
        "completamiento_ponderado_antes": float(before_pct),
        "completamiento_ponderado_despues": float(after_pct),
        "avance_pp": float(round(after_pct - before_pct, 1)),
        "pedidos_completos": int(pd.to_numeric(monitor_df["completo"], errors="coerce").fillna(0).sum()),
        "pedidos_con_avance": int(pd.to_numeric(monitor_df["con_avance"], errors="coerce").fillna(0).sum()),
        "pedidos_sin_avance": int(((pd.to_numeric(monitor_df["sin_avance"], errors="coerce").fillna(0) == 1) & (pd.to_numeric(monitor_df["completo"], errors="coerce").fillna(0) == 0)).sum()),
        "pedidos_enviados_periodo": int(pd.to_numeric(monitor_df.get("es_enviado_periodo"), errors="coerce").fillna(0).sum()),
        "faltante_total": float(round(pd.to_numeric(monitor_df["faltante_total"], errors="coerce").fillna(0).sum(), 1)),
    }


def _build_group_metrics(monitor_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        GROUP_OBJECTIVE: _build_scope_metrics(monitor_df[monitor_df.get("group_reporte") == GROUP_OBJECTIVE].copy()) if not monitor_df.empty else _build_scope_metrics(_empty_df("monitor")),
        GROUP_BACKLOG: _build_scope_metrics(monitor_df[monitor_df.get("group_reporte") == GROUP_BACKLOG].copy()) if not monitor_df.empty else _build_scope_metrics(_empty_df("monitor")),
        GROUP_ALL: _build_scope_metrics(monitor_df),
    }


def _build_impact_metrics(monitor_df: pd.DataFrame, cobertura_df: pd.DataFrame) -> dict[str, Any]:
    if monitor_df.empty:
        return {
            "piezas_asignadas_observadas": 0.0,
            "pedidos_con_avance": 0,
            "clientes_impactados": 0,
            "pedidos_completados_en_entrada": 0,
            "pedidos_sin_avance": 0,
            "pedidos_enviados_periodo": 0,
        }
    deltas = pd.to_numeric(monitor_df["delta_existente"], errors="coerce").fillna(0)
    impacted = monitor_df[deltas != 0].copy()
    enviados_periodo = int(pd.to_numeric(monitor_df.get("es_enviado_periodo"), errors="coerce").fillna(0).sum())
    piezas_series = pd.to_numeric(cobertura_df.get("incremento_observado"), errors="coerce").fillna(0) if not cobertura_df.empty else deltas
    piezas_positivas = float(round(piezas_series[piezas_series > 0].sum(), 1)) if len(piezas_series) else 0.0
    piezas_negativas = float(round((-piezas_series[piezas_series < 0]).sum(), 1)) if len(piezas_series) else 0.0
    piezas_movimiento_total = float(round(piezas_series.abs().sum(), 1)) if len(piezas_series) else 0.0
    return {
        "piezas_asignadas_observadas": piezas_movimiento_total,
        "piezas_aumentadas_observadas": piezas_positivas,
        "piezas_retiradas_observadas": piezas_negativas,
        "pedidos_con_avance": int((deltas > 0).sum()),
        "clientes_impactados": int(impacted["cliente"].fillna("SIN_CLIENTE").nunique()) if not impacted.empty else 0,
        "pedidos_completados_en_entrada": int(((pd.to_numeric(monitor_df.get("completo"), errors="coerce").fillna(0) == 1) & (deltas > 0)).sum()),
        "pedidos_sin_avance": int(((deltas <= 0) & (pd.to_numeric(monitor_df.get("completo"), errors="coerce").fillna(0) == 0)).sum()),
        "pedidos_enviados_periodo": enviados_periodo,
    }


def _build_breakdown_df(group_metrics: dict[str, dict[str, Any]], include_backlog: bool) -> pd.DataFrame:
    rows = []
    obj = group_metrics.get(GROUP_OBJECTIVE, {})
    rows.append({
        "Grupo": GROUP_DISPLAY[GROUP_OBJECTIVE],
        "Pedidos": obj.get("pedidos_en_alcance", 0),
        "% después": f"{obj.get('completamiento_ponderado_despues', 0):.1f}%",
        "Faltante": round(obj.get("faltante_total", 0), 1),
        "Completos": obj.get("pedidos_completos", 0),
        "Con avance": obj.get("pedidos_con_avance", 0),
        "Sin avance": obj.get("pedidos_sin_avance", 0),
    })
    if include_backlog:
        back = group_metrics.get(GROUP_BACKLOG, {})
        rows.append({
            "Grupo": GROUP_DISPLAY[GROUP_BACKLOG],
            "Pedidos": back.get("pedidos_en_alcance", 0),
            "% después": f"{back.get('completamiento_ponderado_despues', 0):.1f}%",
            "Faltante": round(back.get("faltante_total", 0), 1),
            "Completos": back.get("pedidos_completos", 0),
            "Con avance": back.get("pedidos_con_avance", 0),
            "Sin avance": back.get("pedidos_sin_avance", 0),
        })
    return pd.DataFrame(rows)


def build_operational_report_text(payload: dict[str, Any]) -> str:
    scope_label = payload.get("scope_label", "Todas las semanas")
    compare_label = payload.get("compare_label") or "Sin corte anterior para comparación"
    latest_label = payload.get("latest_label") or "Sin corte actual"
    scope_metrics = payload.get("scope_metrics", {})
    impact_metrics = payload.get("impact_metrics", {})
    objective_metrics = payload.get("group_metrics", {}).get(GROUP_OBJECTIVE, {})
    backlog_metrics = payload.get("group_metrics", {}).get(GROUP_BACKLOG, {})
    include_backlog = bool(payload.get("include_backlog"))

    lines: list[str] = []
    lines.append("# Reporte operativo posterior a entrada")
    lines.append(f"- Corte actual: {latest_label}")
    lines.append(f"- Comparación entre cortes: {compare_label}")
    lines.append(f"- Alcance del reporte: {scope_label}")
    lines.append("")
    lines.append("## Resumen ejecutivo")
    lines.append(
        f"El universo reportado pasó de {scope_metrics.get('completamiento_ponderado_antes', 0):.1f}% a "
        f"{scope_metrics.get('completamiento_ponderado_despues', 0):.1f}% de completamiento ponderado "
        f"({scope_metrics.get('avance_pp', 0):+.1f} puntos)."
    )
    lines.append(
        f"La semana objetivo concentra {objective_metrics.get('pedidos_en_alcance', 0)} pedidos, "
        f"{objective_metrics.get('pedidos_con_avance', 0)} con avance en la entrada y un faltante actual de "
        f"{objective_metrics.get('faltante_total', 0):.1f}."
    )
    if include_backlog:
        lines.append(
            f"Además se están monitoreando {backlog_metrics.get('pedidos_en_alcance', 0)} pedidos de arrastre pendiente, "
            f"con {backlog_metrics.get('pedidos_con_avance', 0)} avances observados y un faltante total de "
            f"{backlog_metrics.get('faltante_total', 0):.1f}."
        )
    lines.append(
        f"Entre el corte de comparación y el corte actual se observan {impact_metrics.get('pedidos_con_avance', 0)} pedidos con avance, "
        f"{impact_metrics.get('clientes_impactados', 0)} clientes impactados y "
        f"{impact_metrics.get('piezas_asignadas_observadas', 0):.1f} piezas con cambio observado."
    )
    lines.append(
        f"En el periodo reportado se validan {impact_metrics.get('pedidos_enviados_periodo', 0)} pedidos enviados."
    )
    return "\n".join(lines)


def get_operational_report_payload(
    conn,
    semana_objetivo: str | None = None,
    include_backlog: bool = True,
    max_weeks_back: int | None = None,
    current_corte_id: int | None = None,
    compare_corte_id: int | None = None,
) -> dict[str, Any]:
    current_corte_id = int(current_corte_id) if current_corte_id is not None else get_latest_corte_id(conn)
    compare_corte_id = int(compare_corte_id) if compare_corte_id is not None else get_previous_active_corte_id(conn, current_corte_id) if current_corte_id is not None else None

    latest_meta = _read_corte_meta(conn, current_corte_id)
    previous_meta = _read_corte_meta(conn, compare_corte_id)
    labels = _build_cut_labels(latest_meta, previous_meta)

    panel_all = build_pedido_summary_for_corte(conn, current_corte_id, semana_objetivo=None) if current_corte_id is not None else _empty_df("monitor")
    if not panel_all.empty:
        panel_all["semana_num"] = panel_all.get("semana").map(_extract_semana_num)
        panel_all["semana_display"] = panel_all.get("semana").fillna("SIN_PROGRAMA")
        panel_all = panel_all.sort_values(["semana_num", "pedido_id"], na_position="last").reset_index(drop=True)

    previous_panel_all = build_pedido_summary_for_corte(conn, compare_corte_id, semana_objetivo=None) if compare_corte_id is not None else _empty_df("monitor")
    if not previous_panel_all.empty:
        previous_panel_all["semana_num"] = previous_panel_all.get("semana").map(_extract_semana_num)
        previous_panel_all["semana_display"] = previous_panel_all.get("semana").fillna("SIN_PROGRAMA")
        previous_panel_all = previous_panel_all.sort_values(["semana_num", "pedido_id"], na_position="last").reset_index(drop=True)

    compare_df = compare_selected_cortes(conn, current_corte_id, compare_corte_id)

    panel_scope, panel_objetivo, panel_arrastre, scope_label, scope_note = _build_report_scope(
        panel_all,
        semana_objetivo=semana_objetivo,
        include_backlog=include_backlog,
        max_weeks_back=max_weeks_back,
    )
    previous_scope, _, _, _, _ = _build_report_scope(
        previous_panel_all,
        semana_objetivo=semana_objetivo,
        include_backlog=include_backlog,
        max_weeks_back=max_weeks_back,
    )
    panel_scope = _append_sent_orders_from_previous_scope(
        panel_scope,
        previous_panel_all,
        compare_df,
        semana_objetivo=semana_objetivo,
        include_backlog=include_backlog,
    )

    monitor_df = _merge_scope_with_compare(panel_scope, compare_df)
    monitor_objetivo = monitor_df[monitor_df.get("group_reporte") == GROUP_OBJECTIVE].copy() if not monitor_df.empty else _empty_df("monitor")
    monitor_arrastre = monitor_df[monitor_df.get("group_reporte") == GROUP_BACKLOG].copy() if not monitor_df.empty else _empty_df("monitor")

    cobertura_df, cobertura_cliente = _build_cobertura_observada(conn, current_corte_id, compare_corte_id, monitor_df)

    scope_metrics = _build_scope_metrics(monitor_df)
    group_metrics = _build_group_metrics(monitor_df)
    impact_metrics = _build_impact_metrics(monitor_df, cobertura_df)
    breakdown_df = _build_breakdown_df(group_metrics, include_backlog)

    payload: dict[str, Any] = {
        "panel_all": panel_all,
        "panel_scope": panel_scope,
        "panel_objetivo": panel_objetivo,
        "panel_arrastre": panel_arrastre,
        "monitor_df": monitor_df,
        "monitor_objetivo": monitor_objetivo,
        "monitor_arrastre": monitor_arrastre,
        "cobertura_df": cobertura_df,
        "cobertura_cliente": cobertura_cliente,
        "compare_df": compare_df,
        "scope_metrics": scope_metrics,
        "group_metrics": group_metrics,
        "impact_metrics": impact_metrics,
        "breakdown_df": breakdown_df,
        "latest_corte_id": current_corte_id,
        "previous_corte_id": compare_corte_id,
        "latest_meta": latest_meta,
        "previous_meta": previous_meta,
        "scope_label": scope_label,
        "scope_note": scope_note,
        "include_backlog": include_backlog,
        "max_weeks_back": max_weeks_back,
        "semana_objetivo": semana_objetivo,
        **labels,
    }
    payload["report_text"] = build_operational_report_text(payload)
    return payload
