from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from core.db import get_latest_corte_id, list_pxs_cortes, row_get
from core.queries.panel_queries import sort_semana_values

SIN_PROGRAMA_LABEL = "SIN_PROGRAMA"


def _safe_json_loads(value: object) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        return {}



def _series_or_default(df: pd.DataFrame, column: str, default_value) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default_value] * len(df), index=df.index)



def _parse_mixed_date(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.to_datetime(series)
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text.loc[missing], errors="coerce", dayfirst=True)
    return parsed



def _extract_color_from_description(raw_descripcion: object, producto: object) -> str:
    raw = "" if raw_descripcion is None else str(raw_descripcion).strip()
    prod = "" if producto is None else str(producto).strip()
    if not raw:
        return ""
    desc = raw.split('/', 1)[-1].strip() if '/' in raw else raw
    if not desc:
        return ""
    desc_upper = desc.upper()
    if desc_upper.startswith('BISA '):
        desc = desc[5:].strip()
    elif desc_upper.startswith('IMU '):
        desc = desc[4:].strip()
    elif desc_upper.startswith('IMUSA '):
        desc = desc[6:].strip()
    prod_upper = prod.upper()
    desc_upper = desc.upper()
    if prod and desc_upper.startswith(prod_upper):
        color = desc[len(prod):].strip(' -_/')
        if color:
            return color
    parts = desc.split()
    if not parts:
        return ""
    if len(parts) >= 3:
        return " ".join(parts[-3:])
    return desc



def get_corte_options(conn) -> list[dict[str, Any]]:
    rows = list_pxs_cortes(conn, include_inactive=False)
    options: list[dict[str, Any]] = []
    for row in rows:
        corte_id = int(row_get(row, "id", 0))
        fecha = row_get(row, "fecha_corte", 2)
        hora = row_get(row, "hora_corte", 3)
        label = f"{corte_id} | {fecha} {hora}"
        options.append({"id": corte_id, "label": label})
    return options



def get_enviados_snapshot(conn, corte_id: int | None = None) -> pd.DataFrame:
    corte_id = corte_id or get_latest_corte_id(conn)
    if corte_id is None:
        return pd.DataFrame()

    lineas = pd.read_sql_query(
        """
        SELECT e.corte_id, e.pedido_id, e.cliente, e.producto, e.cantidad_enviada,
               e.raw_descripcion, e.raw_json,
               c.fecha_corte, c.hora_corte, c.nombre_archivo
        FROM pxs_enviados_lineas e
        JOIN pxs_cortes c ON c.id = e.corte_id
        WHERE e.corte_id = ?
        """,
        conn,
        params=(corte_id,),
    )
    if lineas.empty:
        return lineas

    parsed = lineas["raw_json"].apply(_safe_json_loads)
    selected_fields = [
        "cliente", "producto", "serie_documento", "documento", "cantidad", "fecha_captura",
        "fecha_de_entrega", "fecha_produccion", "fecha_logistica", "observacion_inconveniente"
    ]
    parsed_rows: list[dict[str, Any]] = []
    for obj in parsed.tolist():
        parsed_rows.append({f"raw_{field}": obj.get(field) for field in selected_fields})
    parsed_df = pd.DataFrame(parsed_rows, index=lineas.index)

    out = pd.concat([lineas.reset_index(drop=True), parsed_df.reset_index(drop=True)], axis=1)
    out["cliente"] = _series_or_default(out, "cliente", "").fillna("")
    out["cliente"] = out["cliente"].astype(str).replace({"nan": ""})
    raw_cliente = _series_or_default(out, "raw_cliente", "").fillna("").astype(str).replace({"nan": ""})
    out["cliente"] = out["cliente"].where(out["cliente"].str.strip() != "", raw_cliente)

    out["producto"] = _series_or_default(out, "producto", "").fillna("").astype(str)
    raw_producto = _series_or_default(out, "raw_producto", "").fillna("").astype(str)
    out["producto"] = out["producto"].where(out["producto"].str.strip() != "", raw_producto)
    out["color"] = [
        _extract_color_from_description(raw_desc, prod)
        for raw_desc, prod in zip(out["raw_descripcion"].tolist(), out["producto"].tolist())
    ]
    out["serie_documento"] = _series_or_default(out, "raw_serie_documento", "").fillna("").astype(str)
    out["documento"] = _series_or_default(out, "raw_documento", "").fillna("").astype(str)
    out["cantidad_pedida_linea"] = pd.to_numeric(_series_or_default(out, "raw_cantidad", 0), errors="coerce").fillna(0)
    out["cantidad_enviada"] = pd.to_numeric(_series_or_default(out, "cantidad_enviada", 0), errors="coerce").fillna(0)
    out["fecha_captura_dt"] = _parse_mixed_date(_series_or_default(out, "raw_fecha_captura", pd.Series(index=out.index, dtype="object")))
    out["fecha_entrega_dt"] = _parse_mixed_date(_series_or_default(out, "raw_fecha_de_entrega", pd.Series(index=out.index, dtype="object")))
    out["fecha_entrega_dia"] = out["fecha_entrega_dt"].dt.date
    out["fecha_captura_dia"] = out["fecha_captura_dt"].dt.date

    programa = pd.read_sql_query(
        """
        WITH latest_program AS (
            SELECT MAX(id) AS version_id
            FROM programa_versiones
            WHERE COALESCE(is_active, 1) = 1
        )
        SELECT pedido_id,
               MAX(cliente) AS cliente_programa,
               MAX(semana) AS semana,
               MAX(fecha_produccion) AS fecha_produccion,
               MAX(fecha_logistica) AS fecha_logistica,
               MAX(observacion_inconveniente) AS observacion_inconveniente
        FROM programa_pedidos
        WHERE version_id = (SELECT version_id FROM latest_program)
        GROUP BY pedido_id
        """,
        conn,
    )
    if not programa.empty:
        out = out.merge(programa, on="pedido_id", how="left")
        out["cliente"] = out["cliente"].where(out["cliente"].astype(str).str.strip() != "", out["cliente_programa"].fillna(""))
    else:
        out["semana"] = SIN_PROGRAMA_LABEL
        out["fecha_produccion"] = None
        out["fecha_logistica"] = None
        out["observacion_inconveniente"] = ""

    out["semana"] = _series_or_default(out, "semana", SIN_PROGRAMA_LABEL).fillna(SIN_PROGRAMA_LABEL)
    out["semana_display"] = out["semana"].fillna(SIN_PROGRAMA_LABEL).replace({"": SIN_PROGRAMA_LABEL})
    out["sin_programa"] = (out["semana_display"] == SIN_PROGRAMA_LABEL).astype(int)
    out["dias_captura_a_entrega_linea"] = (
        out["fecha_entrega_dt"] - out["fecha_captura_dt"]
    ).dt.days
    out["fill_rate_linea_pct"] = (
        (out["cantidad_enviada"] / out["cantidad_pedida_linea"].replace({0: pd.NA})) * 100
    ).fillna(0)
    out["fill_rate_linea_pct"] = out["fill_rate_linea_pct"].clip(lower=0, upper=100)
    return out



def get_enviados_resumen(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    if snapshot_df.empty:
        return pd.DataFrame()

    def _first_not_empty(series: pd.Series) -> object:
        for value in series:
            if pd.notna(value) and str(value).strip() not in {"", "nan", "None"}:
                return value
        return None

    grouped = snapshot_df.groupby("pedido_id", dropna=False)
    resumen = grouped.agg(
        cliente=("cliente", _first_not_empty),
        serie_documento=("serie_documento", _first_not_empty),
        semana=("semana_display", _first_not_empty),
        fecha_captura_dt=("fecha_captura_dt", "min"),
        fecha_entrega_dt=("fecha_entrega_dt", "max"),
        cantidad_pedida_total=("cantidad_pedida_linea", "sum"),
        piezas_enviadas=("cantidad_enviada", "sum"),
        lineas=("producto", "count"),
        productos_distintos=("producto", "nunique"),
        sin_programa=("sin_programa", "max"),
        fecha_produccion=("fecha_produccion", _first_not_empty),
        fecha_logistica=("fecha_logistica", _first_not_empty),
        observacion=("observacion_inconveniente", _first_not_empty),
    ).reset_index()

    resumen["dias_captura_a_entrega"] = (
        resumen["fecha_entrega_dt"] - resumen["fecha_captura_dt"]
    ).dt.days
    resumen["fill_rate_pct"] = (
        resumen["piezas_enviadas"] / resumen["cantidad_pedida_total"].replace({0: pd.NA}) * 100
    ).fillna(0)
    resumen["fill_rate_pct"] = resumen["fill_rate_pct"].clip(lower=0, upper=100)
    resumen["estado_envio"] = resumen["fill_rate_pct"].apply(lambda v: "COMPLETO" if float(v) >= 99.9 else "PARCIAL")
    resumen["fecha_entrega_label"] = resumen["fecha_entrega_dt"].dt.strftime("%Y-%m-%d").fillna("SIN_FECHA")
    resumen["fecha_captura_label"] = resumen["fecha_captura_dt"].dt.strftime("%Y-%m-%d").fillna("SIN_FECHA")
    resumen["tiempo_disponible"] = resumen["dias_captura_a_entrega"].notna().astype(int)
    resumen = resumen.sort_values(by=["fecha_entrega_dt", "pedido_id"], ascending=[False, True], na_position="last")
    return resumen



def apply_enviados_filters(
    resumen_df: pd.DataFrame,
    lineas_df: pd.DataFrame,
    *,
    selected_weeks: list[str] | None = None,
    selected_clients: list[str] | None = None,
    pedido_text: str = "",
    producto_text: str = "",
    estado_filter: str = "Todos",
    fecha_desde=None,
    fecha_hasta=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if resumen_df.empty:
        return resumen_df.copy(), lineas_df.copy()

    resumen = resumen_df.copy()
    lineas = lineas_df.copy()

    if selected_weeks:
        resumen = resumen[resumen["semana"].fillna(SIN_PROGRAMA_LABEL).isin(selected_weeks)]
    if selected_clients:
        resumen = resumen[resumen["cliente"].fillna("").isin(selected_clients)]
    if pedido_text.strip():
        mask = resumen["pedido_id"].fillna("").str.contains(pedido_text.strip(), case=False, regex=False)
        mask |= resumen["cliente"].fillna("").str.contains(pedido_text.strip(), case=False, regex=False)
        resumen = resumen[mask]
    if estado_filter != "Todos":
        resumen = resumen[resumen["estado_envio"] == estado_filter]
    if fecha_desde is not None:
        resumen = resumen[resumen["fecha_entrega_dt"].dt.date >= fecha_desde]
    if fecha_hasta is not None:
        resumen = resumen[resumen["fecha_entrega_dt"].dt.date <= fecha_hasta]

    allowed = set(resumen["pedido_id"].tolist())
    lineas = lineas[lineas["pedido_id"].isin(allowed)]
    if producto_text.strip():
        lineas = lineas[
            lineas["producto"].fillna("").str.contains(producto_text.strip(), case=False, regex=False)
            | lineas["raw_descripcion"].fillna("").str.contains(producto_text.strip(), case=False, regex=False)
        ]
        allowed = set(lineas["pedido_id"].tolist())
        resumen = resumen[resumen["pedido_id"].isin(allowed)]

    resumen = resumen.sort_values(by=["fecha_entrega_dt", "pedido_id"], ascending=[False, True], na_position="last")
    lineas = lineas.sort_values(by=["fecha_entrega_dt", "pedido_id", "producto"], ascending=[False, True, True], na_position="last")
    return resumen, lineas



def get_enviados_metrics(resumen_df: pd.DataFrame) -> dict[str, Any]:
    if resumen_df.empty:
        return {
            "pedidos": 0,
            "clientes": 0,
            "piezas_enviadas": 0.0,
            "piezas_pedidas": 0.0,
            "fill_rate_global": 0.0,
            "completos": 0,
            "parciales": 0,
            "dias_mediana": None,
            "dias_promedio": None,
            "tiempo_con_datos": 0,
        }
    piezas_enviadas = float(pd.to_numeric(resumen_df["piezas_enviadas"], errors="coerce").fillna(0).sum())
    piezas_pedidas = float(pd.to_numeric(resumen_df["cantidad_pedida_total"], errors="coerce").fillna(0).sum())
    fill_rate = (piezas_enviadas / piezas_pedidas * 100) if piezas_pedidas > 0 else 0.0
    dias = pd.to_numeric(resumen_df["dias_captura_a_entrega"], errors="coerce")
    valid_days = dias.dropna()
    return {
        "pedidos": int(resumen_df["pedido_id"].nunique()),
        "clientes": int(resumen_df["cliente"].fillna("").replace("", pd.NA).dropna().nunique()),
        "piezas_enviadas": piezas_enviadas,
        "piezas_pedidas": piezas_pedidas,
        "fill_rate_global": float(round(fill_rate, 1)),
        "completos": int((resumen_df["estado_envio"] == "COMPLETO").sum()),
        "parciales": int((resumen_df["estado_envio"] == "PARCIAL").sum()),
        "dias_mediana": float(valid_days.median()) if not valid_days.empty else None,
        "dias_promedio": float(valid_days.mean()) if not valid_days.empty else None,
        "tiempo_con_datos": int(valid_days.shape[0]),
    }



def get_trend_by_delivery(resumen_df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(columns=["periodo", "periodo_inicio", "pedidos", "piezas_enviadas"])
    data = resumen_df.dropna(subset=["fecha_entrega_dt"]).copy()
    if data.empty:
        return pd.DataFrame(columns=["periodo", "periodo_inicio", "pedidos", "piezas_enviadas"])
    period = data["fecha_entrega_dt"].dt.to_period("W-MON" if freq == "W" else "D")
    data["periodo"] = period.astype(str)
    data["periodo_inicio"] = period.dt.start_time
    trend = data.groupby(["periodo", "periodo_inicio"], as_index=False).agg(
        pedidos=("pedido_id", "nunique"),
        piezas_enviadas=("piezas_enviadas", "sum"),
    )
    return trend.sort_values("periodo_inicio").reset_index(drop=True)



def get_top_clients(resumen_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(columns=["cliente", "pedidos", "piezas_enviadas"])
    top = resumen_df.groupby("cliente", as_index=False).agg(
        pedidos=("pedido_id", "nunique"),
        piezas_enviadas=("piezas_enviadas", "sum"),
    )
    top = top.sort_values(by=["piezas_enviadas", "pedidos", "cliente"], ascending=[False, False, True])
    return top.head(top_n).reset_index(drop=True)



def get_status_breakdown(resumen_df: pd.DataFrame) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(columns=["estado_envio", "pedidos", "piezas_enviadas"]) 
    out = resumen_df.groupby("estado_envio", as_index=False).agg(
        pedidos=("pedido_id", "nunique"),
        piezas_enviadas=("piezas_enviadas", "sum"),
    )
    order = {"COMPLETO": 0, "PARCIAL": 1}
    out["__order"] = out["estado_envio"].map(order).fillna(99)
    out = out.sort_values(["__order", "estado_envio"]).drop(columns=["__order"]).reset_index(drop=True)
    return out


def get_top_series(resumen_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(columns=["serie_documento", "pedidos", "piezas_enviadas"]) 
    out = resumen_df.copy()
    out["serie_documento"] = out["serie_documento"].fillna("").replace({"": "SIN_SERIE"})
    out = out.groupby("serie_documento", as_index=False).agg(
        pedidos=("pedido_id", "nunique"),
        piezas_enviadas=("piezas_enviadas", "sum"),
    )
    out = out.sort_values(by=["piezas_enviadas", "pedidos", "serie_documento"], ascending=[False, False, True])
    return out.head(top_n).reset_index(drop=True)


def get_week_summary(resumen_df: pd.DataFrame) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(columns=["semana", "pedidos", "piezas_enviadas", "% fill rate", "mediana_dias"]) 
    out = resumen_df.copy()
    out["semana"] = out["semana"].fillna(SIN_PROGRAMA_LABEL).replace({"": SIN_PROGRAMA_LABEL})
    grp = out.groupby("semana", as_index=False).agg(
        pedidos=("pedido_id", "nunique"),
        piezas_pedidas=("cantidad_pedida_total", "sum"),
        piezas_enviadas=("piezas_enviadas", "sum"),
        mediana_dias=("dias_captura_a_entrega", "median"),
    )
    grp["% fill rate"] = (grp["piezas_enviadas"] / grp["piezas_pedidas"].replace({0: pd.NA}) * 100).fillna(0).clip(lower=0, upper=100)
    return grp.sort_values("semana").reset_index(drop=True)


def get_week_options(resumen_df: pd.DataFrame) -> list[str]:
    if resumen_df.empty or "semana" not in resumen_df.columns:
        return []
    values = [str(v).strip() for v in resumen_df["semana"].fillna(SIN_PROGRAMA_LABEL).tolist() if str(v).strip()]
    return sort_semana_values(values)



def build_summary_table(resumen_df: pd.DataFrame) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame(
            columns=[
                "Pedido", "Cliente", "Fecha captura", "Fecha entrega",
                "Días captura→envío", "Piezas pedidas", "Piezas enviadas", "% fill rate", "Estado", "Observación"
            ]
        )
    out = resumen_df.copy()
    out["Pedido"] = out["pedido_id"]
    out["Cliente"] = out["cliente"].fillna("")
    out["Fecha captura"] = out["fecha_captura_label"]
    out["Fecha entrega"] = out["fecha_entrega_label"]
    out["Días captura→envío"] = pd.to_numeric(out["dias_captura_a_entrega"], errors="coerce").round(1)
    out["Piezas pedidas"] = pd.to_numeric(out["cantidad_pedida_total"], errors="coerce").fillna(0)
    out["Piezas enviadas"] = pd.to_numeric(out["piezas_enviadas"], errors="coerce").fillna(0)
    out["% fill rate"] = pd.to_numeric(out["fill_rate_pct"], errors="coerce").fillna(0).round(1)
    out["Estado"] = out["estado_envio"]
    out["Observación"] = out["observacion"].fillna("")
    cols = [
        "Pedido", "Cliente", "Fecha captura", "Fecha entrega",
        "Días captura→envío", "Piezas pedidas", "Piezas enviadas", "% fill rate", "Estado", "Observación"
    ]
    return out[cols].copy()



def build_line_detail_table(lineas_df: pd.DataFrame) -> pd.DataFrame:
    if lineas_df.empty:
        return pd.DataFrame(columns=["Pedido", "Cliente", "Producto", "Color", "Fecha entrega", "Piezas enviadas", "Cantidad pedida", "% fill rate línea"])
    out = lineas_df.copy()
    out["Pedido"] = out["pedido_id"]
    out["Cliente"] = out["cliente"].fillna("")
    out["Producto"] = out["producto"].fillna("")
    out["Color"] = out["color"].fillna("")
    out["Fecha entrega"] = out["fecha_entrega_dt"].dt.strftime("%Y-%m-%d").fillna("SIN_FECHA")
    out["Piezas enviadas"] = pd.to_numeric(out["cantidad_enviada"], errors="coerce").fillna(0)
    out["Cantidad pedida"] = pd.to_numeric(out["cantidad_pedida_linea"], errors="coerce").fillna(0)
    out["% fill rate línea"] = pd.to_numeric(out["fill_rate_linea_pct"], errors="coerce").fillna(0).round(1)
    return out[["Pedido", "Cliente", "Producto", "Color", "Fecha entrega", "Piezas enviadas", "Cantidad pedida", "% fill rate línea"]].copy()
