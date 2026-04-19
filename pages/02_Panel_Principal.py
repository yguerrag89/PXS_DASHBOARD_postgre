from __future__ import annotations

import math
import textwrap
from datetime import date

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import streamlit as st

from core.db import get_connection, init_db
from core.queries.panel_queries import (
    get_avance_chart_data,
    get_corte_movements,
    get_panel_base,
    get_panel_metrics,
    sort_semana_values,
)


st.set_page_config(page_title="Panel principal", page_icon="📊", layout="wide")
init_db()

st.title("📊 Panel principal")
st.caption("Vista principal para consulta del universo completo de pedidos, su avance y el detalle filtrado del corte actual.")

SIN_PROGRAMA_LABEL = "SIN_PROGRAMA"


def _safe_sum(df: pd.DataFrame, column: str) -> int:
    if df.empty or column not in df.columns:
        return 0
    return int(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())


def _truncate_text(value: object, width: int = 24) -> str:
    text = str(value or "").strip()
    return textwrap.shorten(text, width=width, placeholder="...") if text else "-"


def _build_main_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Pedido",
                "Cliente",
                "Semana",
                "Estado",
                "Riesgo",
                "% cumplimiento",
                "Existente",
                "Faltante",
                "Fecha producción",
                "Observación / inconveniente",
            ]
        )

    table = df.copy()
    cliente_programa = table["cliente_programa"] if "cliente_programa" in table.columns else ""
    table["Pedido"] = table["pedido_id"]
    table["Cliente"] = table["cliente"].fillna(cliente_programa).fillna("")
    table["Semana"] = table["semana_display"].fillna(SIN_PROGRAMA_LABEL)
    table["Estado"] = table["estado"].fillna("")
    table["Riesgo"] = table["riesgo"].fillna("")
    table["% cumplimiento"] = pd.to_numeric(table.get("porcentaje_completado"), errors="coerce").fillna(0).round(1)
    table["Existente"] = pd.to_numeric(table.get("existente_total"), errors="coerce").fillna(0)
    table["Faltante"] = pd.to_numeric(table.get("faltante_total"), errors="coerce").fillna(0)
    table["Fecha producción"] = table["fecha_produccion_display"].fillna("SIN_FECHA")
    table["Observación / inconveniente"] = table["observacion_inconveniente"].fillna("")

    visible_cols = [
        "Pedido",
        "Cliente",
        "Semana",
        "Estado",
        "Riesgo",
        "% cumplimiento",
        "Existente",
        "Faltante",
        "Fecha producción",
        "Observación / inconveniente",
    ]

    table["_sin_programa_order"] = (table["Semana"] == SIN_PROGRAMA_LABEL).astype(int)
    table["_fecha_prod_order"] = pd.to_datetime(table.get("fecha_produccion"), errors="coerce")
    table["_faltante_order"] = pd.to_numeric(table.get("faltante_total"), errors="coerce").fillna(0)
    table["_pct_order"] = pd.to_numeric(table.get("porcentaje_completado"), errors="coerce").fillna(0)
    table = table.sort_values(
        by=["_sin_programa_order", "_fecha_prod_order", "_faltante_order", "_pct_order", "Pedido"],
        ascending=[False, True, False, True, True],
        na_position="last",
    )
    return table[visible_cols].copy()



def _sync_panel_filter_state(semana_options: list[str]) -> None:
    if "panel_selected_semanas" not in st.session_state:
        st.session_state.panel_selected_semanas = semana_options
    else:
        current = [s for s in st.session_state.panel_selected_semanas if s in semana_options]
        st.session_state.panel_selected_semanas = current or semana_options

    st.session_state.setdefault("panel_selected_clientes", [])
    st.session_state.setdefault("panel_pedido_text", "")
    st.session_state.setdefault("panel_risk_filter", "Todos")
    st.session_state.setdefault("panel_estado_filter", "Todos")
    st.session_state.setdefault("panel_only_incomplete", False)
    st.session_state.setdefault("panel_include_no_prod_date", True)
    st.session_state.setdefault("panel_apply_prod_date_filter", False)



def _build_filter_summary(
    selected_semanas: list[str],
    selected_clientes: list[str],
    pedido_text: str,
    risk_filter: str,
    estado_filter: str,
    only_incomplete: bool,
    apply_prod_date_filter: bool,
    prod_date_from: date | None,
    prod_date_to: date | None,
    include_no_prod_date: bool,
) -> str:
    parts: list[str] = []
    parts.append("Semanas: " + (", ".join(selected_semanas) if selected_semanas else "Todas"))
    parts.append(
        "Clientes: "
        + (
            ", ".join(selected_clientes[:3]) + ("..." if len(selected_clientes) > 3 else "")
            if selected_clientes
            else "Todos"
        )
    )
    parts.append(f"Pedido: {pedido_text.strip() or 'Todos'}")
    parts.append(f"Riesgo: {risk_filter}")
    parts.append(f"Estado: {estado_filter}")
    if only_incomplete:
        parts.append("Solo incompletos")
    if apply_prod_date_filter and prod_date_from and prod_date_to:
        parts.append(f"Producción: {prod_date_from.isoformat()} a {prod_date_to.isoformat()}")
    if include_no_prod_date:
        parts.append("Incluye SIN_FECHA")
    return " | ".join(parts)



def _build_horizontal_labels(plot_df: pd.DataFrame) -> list[str]:
    pedido_series = plot_df.get("pedido_id", pd.Series([""] * len(plot_df), index=plot_df.index)).fillna("").astype(str)
    cliente_series = plot_df.get("cliente", pd.Series([""] * len(plot_df), index=plot_df.index)).fillna("").astype(str)
    labels: list[str] = []
    for pedido, cliente in zip(pedido_series.tolist(), cliente_series.tolist()):
        labels.append(f"{_truncate_text(pedido, 18)} | {_truncate_text(cliente, 28)}")
    return labels



def _plot_horizontal_bars(
    df: pd.DataFrame,
    value_col: str,
    metric_label: str,
    *,
    fixed_0_100: bool = False,
    scale_mode: str = "auto",
    zoom_max: float | None = None,
):
    plot_df = df.copy()
    if plot_df.empty:
        return None, 0

    values = pd.to_numeric(plot_df[value_col], errors="coerce").fillna(0)
    labels = _build_horizontal_labels(plot_df)
    y_pos = list(range(len(plot_df)))

    fig_height = max(5.0, min(28.0, 0.48 * len(plot_df) + 2.5))
    fig, ax = plt.subplots(figsize=(13.5, fig_height))
    ax.barh(y_pos, values)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel(metric_label)
    ax.invert_yaxis()

    clipped_count = 0
    max_value = float(values.max()) if len(values) else 0.0

    if fixed_0_100:
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    else:
        if scale_mode == "log":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlabel(f"{metric_label} (escala logarítmica)")
        elif scale_mode == "zoom":
            upper = float(zoom_max or 0)
            if upper <= 0:
                upper = max(1.0, max_value)
            ax.set_xlim(0, upper)
            clipped_count = int((values > upper).sum())
            if clipped_count > 0:
                ax.axvline(upper, linestyle="--", linewidth=1, alpha=0.6)
        else:
            upper = max_value * 1.1 if max_value > 0 else 1.0
            ax.set_xlim(0, upper)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    fig.tight_layout()
    return fig, clipped_count


with get_connection() as conn:
    base_df_all = get_panel_base(conn)

if base_df_all.empty:
    st.info("Todavía no hay información cargada. Ve primero a la página 'Carga'.")
    st.stop()

base_df_all = base_df_all.copy()
base_df_all["semana_display"] = base_df_all["semana_display"].fillna(SIN_PROGRAMA_LABEL)
base_df_all["fecha_produccion_dt"] = pd.to_datetime(base_df_all.get("fecha_produccion"), errors="coerce")
base_df_all["fecha_produccion_date"] = base_df_all["fecha_produccion_dt"].dt.date

semana_options = sort_semana_values(base_df_all["semana_display"].astype(str).tolist())
_sync_panel_filter_state(semana_options)

header_left, header_right = st.columns([0.8, 0.2])
with header_left:
    st.caption("Primero revisa el universo completo; luego usa los filtros para recortar la vista y bajar al detalle operativo.")
with header_right:
    if st.button("Limpiar filtros", use_container_width=True):
        st.session_state.panel_selected_semanas = semana_options
        st.session_state.panel_selected_clientes = []
        st.session_state.panel_pedido_text = ""
        st.session_state.panel_risk_filter = "Todos"
        st.session_state.panel_estado_filter = "Todos"
        st.session_state.panel_only_incomplete = False
        st.session_state.panel_include_no_prod_date = True
        st.session_state.panel_apply_prod_date_filter = False
        st.rerun()

st.subheader("1. Universo completo de pedidos cargados")
st.caption(f"Pedidos totales en el corte actual: {len(base_df_all)}")
st.dataframe(_build_main_table(base_df_all), use_container_width=True, hide_index=True, height=340)

with st.container(border=True):
    st.subheader("2. Filtros")
    selected_semanas = st.multiselect(
        "Semana(s) a analizar",
        options=semana_options,
        key="panel_selected_semanas",
        help="Incluye también la etiqueta SIN_PROGRAMA para revisar pedidos que todavía no aparecen en el programa.",
    )

    base_df = base_df_all.copy()
    if selected_semanas:
        base_df = base_df[base_df["semana_display"].fillna(SIN_PROGRAMA_LABEL).isin(selected_semanas)].copy()

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
    cliente_options = sorted([c for c in base_df["cliente"].fillna("").astype(str).unique().tolist() if c.strip()])
    selected_clientes = filter_col1.multiselect(
        "Cliente(s)",
        options=cliente_options,
        key="panel_selected_clientes",
        help="Puedes escribir para encontrar clientes más rápido.",
    )
    pedido_text = filter_col2.text_input("Buscar pedido", key="panel_pedido_text")
    risk_filter = filter_col3.selectbox("Riesgo", ["Todos", "ROJO", "AMARILLO", "VERDE", "SIN_FECHA"], key="panel_risk_filter")
    estado_filter = filter_col4.selectbox("Estado", ["Todos", "COMPLETO", "EN_PROCESO", "SIN_AVANCE"], key="panel_estado_filter")

    d1, d2, d3, d4 = st.columns([0.22, 0.22, 0.28, 0.28])
    apply_prod_date_filter = d1.checkbox("Filtrar por fecha de producción", key="panel_apply_prod_date_filter")
    include_no_prod_date = d2.checkbox("Incluir pedidos sin fecha", key="panel_include_no_prod_date")
    only_incomplete = d3.checkbox("Solo pedidos incompletos", key="panel_only_incomplete")

    valid_prod_dates = base_df_all["fecha_produccion_date"].dropna()
    if not valid_prod_dates.empty:
        min_prod_date = valid_prod_dates.min()
        max_prod_date = valid_prod_dates.max()
    else:
        min_prod_date = date.today()
        max_prod_date = date.today()

    prod_date_from = d4.date_input(
        "Desde",
        value=min_prod_date,
        min_value=min_prod_date,
        max_value=max_prod_date,
        disabled=not apply_prod_date_filter,
        key="panel_prod_date_from",
    )
    prod_date_to = st.date_input(
        "Hasta",
        value=max_prod_date,
        min_value=min_prod_date,
        max_value=max_prod_date,
        disabled=not apply_prod_date_filter,
        key="panel_prod_date_to",
    )

filtered_df = base_df.copy()
if selected_clientes:
    filtered_df = filtered_df[filtered_df["cliente"].fillna("").isin(selected_clientes)].copy()
if pedido_text:
    term = pedido_text.strip().lower()
    filtered_df = filtered_df[filtered_df["pedido_id"].fillna("").str.lower().str.contains(term)].copy()
if risk_filter != "Todos":
    filtered_df = filtered_df[filtered_df["riesgo"] == risk_filter].copy()
if estado_filter != "Todos":
    filtered_df = filtered_df[filtered_df["estado"] == estado_filter].copy()
if only_incomplete:
    filtered_df = filtered_df[filtered_df["estado"] != "COMPLETO"].copy()
if apply_prod_date_filter:
    start_date = min(prod_date_from, prod_date_to)
    end_date = max(prod_date_from, prod_date_to)
    dated_mask = filtered_df["fecha_produccion_date"].between(start_date, end_date)
    if include_no_prod_date:
        dated_mask = dated_mask | filtered_df["fecha_produccion_date"].isna()
    filtered_df = filtered_df[dated_mask].copy()
else:
    if not include_no_prod_date:
        filtered_df = filtered_df[filtered_df["fecha_produccion_date"].notna()].copy()

metrics = get_panel_metrics(filtered_df)

st.subheader("3. Resumen del filtro actual")
st.caption(
    _build_filter_summary(
        selected_semanas,
        selected_clientes,
        pedido_text,
        risk_filter,
        estado_filter,
        only_incomplete,
        apply_prod_date_filter,
        min(prod_date_from, prod_date_to) if apply_prod_date_filter else None,
        max(prod_date_from, prod_date_to) if apply_prod_date_filter else None,
        include_no_prod_date,
    )
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Pedidos visibles", metrics["pedidos_visibles"])
c2.metric("Clientes visibles", int(filtered_df["cliente"].fillna("").replace("", pd.NA).dropna().nunique()))
c3.metric("Completos", metrics["pedidos_completos"])
c4.metric("Sin programa", metrics.get("sin_programa", 0))
c5.metric("Sin fecha producción", metrics.get("sin_fecha_produccion", 0))
c6.metric("Con avance", int(pd.to_numeric(filtered_df.get("tuvo_avance"), errors="coerce").fillna(0).sum()) if "tuvo_avance" in filtered_df.columns else 0)

x1, x2, x3 = st.columns(3)
x1.metric("% cumplimiento ponderado", f"{(pd.to_numeric(filtered_df.get('existente_total'), errors='coerce').fillna(0).sum() / max(pd.to_numeric(filtered_df.get('cantidad_total'), errors='coerce').fillna(0).sum(), 1)) * 100:.1f}%")
x2.metric("Existente visible", _safe_sum(filtered_df, "existente_total"))
x3.metric("Faltante visible", _safe_sum(filtered_df, "faltante_total"))

if metrics.get("sin_programa", 0) > 0:
    st.warning(f"Hay {metrics['sin_programa']} pedido(s) visibles marcados como {SIN_PROGRAMA_LABEL}. Eso indica que están en el PXS pero todavía no cruzan con el programa.")
if filtered_df.empty:
    st.warning("No hay pedidos para mostrar con los filtros actuales. Ajusta la selección o limpia filtros.")
    st.stop()

st.subheader("4. Avance de pedidos filtrados")
metric_col1, metric_col2 = st.columns([0.68, 0.32])
metric_choice = metric_col1.radio("Ver por", ["% cumplimiento", "Existencias"], horizontal=True)
metric_col = "porcentaje_completado" if metric_choice == "% cumplimiento" else "existente_total"
chart_data = get_avance_chart_data(filtered_df, metrica=metric_col)

scale_mode = "auto"
zoom_max = None
if metric_choice == "Existencias" and not chart_data.empty:
    max_visible = float(pd.to_numeric(chart_data["metric_value"], errors="coerce").fillna(0).max())
    ctrl1, ctrl2 = st.columns([0.42, 0.58])
    scale_label = ctrl1.radio(
        "Escala de existencias",
        ["Automática", "Logarítmica", "Zoom manual"],
        horizontal=True,
    )
    if scale_label == "Logarítmica":
        scale_mode = "log"
        st.caption("La escala logarítmica ayuda a que los pedidos pequeños sigan siendo visibles aunque existan pedidos muy grandes.")
    elif scale_label == "Zoom manual":
        scale_mode = "zoom"
        max_slider = max(1, int(max_visible))
        default_zoom = max(1, min(max_slider, int(max_visible * 0.35) if max_visible > 10 else max_slider))
        zoom_max = ctrl2.slider(
            "Límite superior del eje X",
            min_value=1,
            max_value=max_slider,
            value=default_zoom,
            help="Úsalo para acercarte a pedidos pequeños. Los valores por encima del límite se recortan solo de forma visual.",
        )
    else:
        st.caption("La escala automática muestra el rango completo real de existencias visibles.")

if chart_data.empty:
    st.info("Sin datos para graficar.")
else:
    if metric_choice == "% cumplimiento":
        fig, _ = _plot_horizontal_bars(
            chart_data,
            "metric_value",
            "% cumplimiento",
            fixed_0_100=True,
        )
        st.pyplot(fig, clear_figure=True, use_container_width=True)
        st.caption("Para porcentaje, el eje X se mantiene fijo de 0 a 100% para comparar todos los pedidos con la misma referencia.")
    else:
        fig, clipped_count = _plot_horizontal_bars(
            chart_data,
            "metric_value",
            "Existencias",
            scale_mode=scale_mode,
            zoom_max=zoom_max,
        )
        st.pyplot(fig, clear_figure=True, use_container_width=True)
        if scale_mode == "zoom" and clipped_count > 0:
            st.warning(f"Hay {clipped_count} pedido(s) por encima del límite del eje X. Se recortan solo para facilitar la lectura visual.")

st.subheader("5. Tabla detallada")
st.caption(f"Pedidos visibles en la tabla: {len(filtered_df)}")
st.dataframe(_build_main_table(filtered_df), use_container_width=True, hide_index=True, height=520)

with get_connection() as conn:
    movements = get_corte_movements(conn)

with st.expander("Comparativo global entre el último corte y el anterior", expanded=False):
    st.caption("Esta sección es global: compara cortes completos y no cambia con los filtros de semana, cliente, riesgo o estado.")
    if movements["compare_df"].empty:
        st.info("Todavía no hay corte anterior para comparar.")
    else:
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Con avance", movements["pedidos_con_avance"])
        mc2.metric("Completados en corte", movements["pedidos_completados_en_corte"])
        mc3.metric("Nuevos", movements["pedidos_nuevos"])
        mc4.metric("Desaparecidos", movements["pedidos_desaparecidos"])
        mc5.metric("Enviados validados", movements["pedidos_enviados_validados"])
        compare_preview = movements["compare_df"].copy()
        preview_cols = [
            c
            for c in [
                "pedido_id",
                "cliente_actual",
                "delta_existente",
                "delta_faltante",
                "avance",
                "completo_en_corte",
                "nuevo_en_corte",
                "desaparecio_en_corte",
                "enviado_validado",
            ]
            if c in compare_preview.columns
        ]
        st.dataframe(compare_preview[preview_cols], use_container_width=True, hide_index=True)
