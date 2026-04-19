from __future__ import annotations

from datetime import date

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st

from core.db import get_connection, init_db
from core.queries.enviados_queries import (
    apply_enviados_filters,
    build_line_detail_table,
    build_summary_table,
    get_corte_options,
    get_enviados_metrics,
    get_enviados_resumen,
    get_enviados_snapshot,
    get_top_clients,
    get_trend_by_delivery,
    get_week_options,
    get_week_summary,
)

st.set_page_config(page_title="Dashboard enviados", page_icon="🚚", layout="wide")
init_db()

st.title("🚚 Dashboard de pedidos enviados")
st.caption(
    "KPIs y tendencias del universo de pedidos ya enviados. Esta vista trabaja con la hoja 2026 del corte seleccionado y resume los pedidos enviados hasta ese momento."
)


def _format_number(value: float | int | None, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "-"
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", ",")
    return f"{float(value):,.{digits}f}".replace(",", ",")



def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8-sig")


def _render_status_chart(status_df: pd.DataFrame):
    if status_df.empty:
        st.info("No hay pedidos para desglosar por estado.")
        return
    plot_df = status_df.copy().sort_values("pedidos", ascending=True)
    fig_height = max(3.5, 0.7 * len(plot_df) + 1.6)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    y = range(len(plot_df))
    ax.barh(y, pd.to_numeric(plot_df["pedidos"], errors="coerce").fillna(0))
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot_df["estado_envio"].astype(str).tolist(), fontsize=10)
    ax.set_xlabel("Pedidos")
    ax.set_title("Desglose por estado de envío")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


def _render_top_series_chart(series_df: pd.DataFrame):
    if series_df.empty:
        st.info("No hay series suficientes para mostrar ranking.")
        return
    plot_df = series_df.copy().sort_values("piezas_enviadas", ascending=True)
    fig_height = max(3.8, min(7.8, 0.55 * len(plot_df) + 1.8))
    fig, ax = plt.subplots(figsize=(10.5, fig_height))
    y = range(len(plot_df))
    ax.barh(y, pd.to_numeric(plot_df["piezas_enviadas"], errors="coerce").fillna(0))
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot_df["serie_documento"].astype(str).tolist(), fontsize=9)
    ax.set_xlabel("Piezas enviadas")
    ax.set_title("Top series por piezas enviadas")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


def _render_trend_chart(trend_df: pd.DataFrame, granularity_label: str):
    if trend_df.empty:
        st.info("No hay suficientes fechas de entrega para graficar la tendencia.")
        return

    plot_df = trend_df.copy()
    if "periodo_inicio" in plot_df.columns:
        plot_df["periodo_inicio"] = pd.to_datetime(plot_df["periodo_inicio"], errors="coerce")
    else:
        plot_df["periodo_inicio"] = pd.to_datetime(plot_df["periodo"], errors="coerce")
    plot_df = plot_df.dropna(subset=["periodo_inicio"]).sort_values("periodo_inicio")
    if plot_df.empty:
        st.info("No hay suficientes fechas válidas para graficar la tendencia.")
        return

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    pedidos = pd.to_numeric(plot_df["pedidos"], errors="coerce").fillna(0)
    piezas = pd.to_numeric(plot_df["piezas_enviadas"], errors="coerce").fillna(0)
    ax.plot(plot_df["periodo_inicio"], pedidos, marker="o", linewidth=1.8, label="Pedidos enviados")
    ax.set_ylabel("Pedidos enviados")
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(f"Tendencia de pedidos enviados por {granularity_label.lower()}")
    _format_date_axis(ax)

    ax2 = ax.twinx()
    ax2.plot(plot_df["periodo_inicio"], piezas, marker="s", linewidth=1.6, alpha=0.75, label="Piezas enviadas")
    ax2.set_ylabel("Piezas enviadas")

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)



def _render_top_clients_chart(top_clients_df: pd.DataFrame):
    if top_clients_df.empty:
        st.info("No hay clientes para mostrar en el ranking actual.")
        return
    plot_df = top_clients_df.copy().sort_values("piezas_enviadas", ascending=True)
    fig_height = max(4.2, min(8.5, 0.45 * len(plot_df) + 1.8))
    fig, ax = plt.subplots(figsize=(12.5, fig_height))
    y = range(len(plot_df))
    ax.barh(y, pd.to_numeric(plot_df["piezas_enviadas"], errors="coerce").fillna(0))
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot_df["cliente"].astype(str).tolist(), fontsize=9)
    ax.set_xlabel("Piezas enviadas")
    ax.set_title("Top clientes por piezas enviadas")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)



def _coerce_reasonable_dates(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.to_datetime(series)
    parsed = pd.to_datetime(series, errors="coerce")
    # Some legacy program dates contain year 0001 or other placeholders.
    invalid_year = parsed.notna() & ((parsed.dt.year < 2000) | (parsed.dt.year > 2100))
    parsed.loc[invalid_year] = pd.NaT
    return parsed



def _build_time_behavior_base(
    resumen_df: pd.DataFrame,
    value_col: str,
    valid_cols: list[str],
    *,
    min_reasonable: float | None = None,
    max_reasonable: float | None = None,
    clip_display_quantile: float | None = None,
) -> pd.DataFrame:
    if resumen_df.empty:
        return pd.DataFrame()
    base = resumen_df.copy()
    required = ["fecha_entrega_dt"] + valid_cols
    base = base.dropna(subset=required).copy()
    if base.empty:
        return base
    base = base.sort_values("fecha_entrega_dt").reset_index(drop=True)
    base[value_col] = pd.to_numeric(base[value_col], errors="coerce")
    base = base.dropna(subset=[value_col]).copy()
    if base.empty:
        return base
    if min_reasonable is not None:
        base = base[base[value_col] >= min_reasonable].copy()
    if max_reasonable is not None:
        base = base[base[value_col] <= max_reasonable].copy()
    if base.empty:
        return base
    window = min(14, max(5, len(base) // 6 or 5))
    base["tendencia"] = base[value_col].rolling(window=window, min_periods=max(3, window // 2)).median()
    if clip_display_quantile is not None and not base.empty:
        upper = base[value_col].quantile(clip_display_quantile)
        if pd.notna(upper) and np.isfinite(float(upper)):
            base["display_upper"] = float(upper)
    return base



def _format_date_axis(ax):
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.grid(alpha=0.25)



def _render_time_behavior_chart(
    base_df: pd.DataFrame,
    *,
    value_col: str,
    title: str,
    y_label: str,
    y_limits=None,
    show_zero=False,
    reference_line: float | None = None,
    reference_label: str | None = None,
):
    if base_df.empty:
        st.info(f"No hay datos suficientes para mostrar: {title.lower()}.")
        return
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.scatter(base_df["fecha_entrega_dt"], base_df[value_col], alpha=0.7, s=22)
    if "tendencia" in base_df.columns and base_df["tendencia"].notna().any():
        ax.plot(base_df["fecha_entrega_dt"], base_df["tendencia"], linewidth=2.0)
    ax.set_title(title)
    ax.set_xlabel("Fecha de entrega")
    ax.set_ylabel(y_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    elif "display_upper" in base_df.columns and base_df["display_upper"].notna().any():
        upper = float(base_df["display_upper"].dropna().iloc[0])
        current_min = min(0, float(pd.to_numeric(base_df[value_col], errors="coerce").min()))
        ax.set_ylim(current_min - (0.05 * max(1, upper)), upper * 1.1)
    if show_zero:
        ax.axhline(0, linewidth=1.0)
    if reference_line is not None:
        ax.axhline(reference_line, linewidth=1.0, linestyle="--")
        if reference_label:
            ax.text(
                0.995,
                reference_line,
                f" {reference_label}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="bottom",
                fontsize=9,
            )
    _format_date_axis(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


with get_connection() as conn:
    corte_options = get_corte_options(conn)

if not corte_options:
    st.info("Todavía no hay cortes PXS cargados. Ve primero a la página 'Carga'.")
    st.stop()

option_map = {opt["label"]: opt["id"] for opt in corte_options}
default_label = corte_options[0]["label"]

with st.sidebar:
    st.subheader("Configuración del dashboard")
    selected_corte_label = st.selectbox("Corte base de enviados", options=list(option_map.keys()), index=0)
    trend_mode = st.radio("Agrupar tendencia por", options=["Día", "Semana"], horizontal=True)
    top_clients_n = st.slider("Top clientes", min_value=5, max_value=20, value=10, step=1)
    include_sin_programa = st.checkbox("Incluir pedidos sin programa", value=True)

selected_corte_id = option_map[selected_corte_label]
with get_connection() as conn:
    snapshot_df = get_enviados_snapshot(conn, selected_corte_id)

if snapshot_df.empty:
    st.warning("El corte seleccionado no tiene líneas enviadas disponibles.")
    st.stop()

resumen_df = get_enviados_resumen(snapshot_df)
week_options = get_week_options(resumen_df)
client_options = sorted([c for c in resumen_df["cliente"].fillna("").astype(str).unique().tolist() if c])
min_delivery = resumen_df["fecha_entrega_dt"].min()
max_delivery = resumen_df["fecha_entrega_dt"].max()

st.markdown("### Filtros")
colf1, colf2, colf3, colf4 = st.columns([1.0, 1.0, 1.0, 1.0])
with colf1:
    selected_weeks = st.multiselect("Semana", options=week_options, default=[])
with colf2:
    selected_clients = st.multiselect("Cliente", options=client_options, default=[])
with colf3:
    estado_filter = st.selectbox("Estado de envío", options=["Todos", "COMPLETO", "PARCIAL"], index=0)
with colf4:
    pedido_text = st.text_input("Buscar pedido o cliente", value="")

serie_options = sorted([s for s in resumen_df["serie_documento"].fillna("").replace({"": "SIN_SERIE"}).astype(str).unique().tolist() if s])
colf5, colf6, colf7, colf8 = st.columns([1.0, 1.0, 1.0, 1.0])
with colf5:
    selected_series = st.multiselect("Serie", options=serie_options, default=[])
with colf6:
    producto_text = st.text_input("Filtrar por producto", value="")
with colf7:
    fecha_desde = st.date_input(
        "Fecha entrega desde",
        value=min_delivery.date() if pd.notna(min_delivery) else None,
        min_value=min_delivery.date() if pd.notna(min_delivery) else None,
        max_value=max_delivery.date() if pd.notna(max_delivery) else None,
    ) if pd.notna(min_delivery) else None
with colf8:
    fecha_hasta = st.date_input(
        "Fecha entrega hasta",
        value=max_delivery.date() if pd.notna(max_delivery) else None,
        min_value=min_delivery.date() if pd.notna(min_delivery) else None,
        max_value=max_delivery.date() if pd.notna(max_delivery) else None,
    ) if pd.notna(max_delivery) else None

filtered_resumen, filtered_lineas = apply_enviados_filters(
    resumen_df,
    snapshot_df,
    selected_weeks=selected_weeks,
    selected_clients=selected_clients,
    pedido_text=pedido_text,
    producto_text=producto_text,
    estado_filter=estado_filter,
    fecha_desde=fecha_desde,
    fecha_hasta=fecha_hasta,
)
if selected_series:
    selected_series_norm = set(selected_series)
    filtered_resumen = filtered_resumen[
        filtered_resumen["serie_documento"].fillna("").replace({"": "SIN_SERIE"}).isin(selected_series_norm)
    ]
    filtered_lineas = filtered_lineas[
        filtered_lineas["pedido_id"].isin(set(filtered_resumen["pedido_id"].tolist()))
    ]
if not include_sin_programa:
    filtered_resumen = filtered_resumen[filtered_resumen["sin_programa"].fillna(0).astype(int) == 0]
    filtered_lineas = filtered_lineas[
        filtered_lineas["pedido_id"].isin(set(filtered_resumen["pedido_id"].tolist()))
    ]

metrics = get_enviados_metrics(filtered_resumen)

st.markdown("### KPIs de pedidos enviados")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Pedidos enviados", metrics["pedidos"])
col2.metric("Clientes", metrics["clientes"])
col3.metric("Piezas enviadas", _format_number(metrics["piezas_enviadas"], 0))
col4.metric("Fill rate global", f"{metrics['fill_rate_global']:.1f}%")

col5, col6, col7, col8 = st.columns(4)
col5.metric("Completos", metrics["completos"])
col6.metric("Parciales", metrics["parciales"])
col7.metric("Mediana días captura→envío", _format_number(metrics["dias_mediana"], 1))
col8.metric("Promedio días captura→envío", _format_number(metrics["dias_promedio"], 1))

st.caption(
    f"Corte base: {selected_corte_label}. Pedidos con tiempo captura→envío disponible: {metrics['tiempo_con_datos']} de {metrics['pedidos']}."
)

col9, col10, col11, col12 = st.columns(4)
porc_completos = (metrics["completos"] / metrics["pedidos"] * 100) if metrics["pedidos"] else 0
porc_sin_programa = (filtered_resumen["sin_programa"].fillna(0).astype(int).sum() / metrics["pedidos"] * 100) if metrics["pedidos"] else 0
col9.metric("% completos", f"{porc_completos:.1f}%")
col10.metric("Sin programa", int(filtered_resumen["sin_programa"].fillna(0).astype(int).sum()))
col11.metric("% sin programa", f"{porc_sin_programa:.1f}%")
col12.metric("Series visibles", int(filtered_resumen["serie_documento"].fillna("").replace({"": pd.NA}).dropna().nunique()))

left, right = st.columns([1.2, 0.8])
with left:
    trend_df = get_trend_by_delivery(filtered_resumen, freq="W" if trend_mode == "Semana" else "D")
    _render_trend_chart(trend_df, trend_mode)
with right:
    top_clients_df = get_top_clients(filtered_resumen, top_n=top_clients_n)
    _render_top_clients_chart(top_clients_df)

st.markdown("### Comportamiento de enviados en el tiempo")
time_df = _build_time_behavior_base(
    filtered_resumen,
    value_col="dias_captura_a_entrega",
    valid_cols=["dias_captura_a_entrega"],
    min_reasonable=0,
    max_reasonable=600,
    clip_display_quantile=0.97,
)
compl_df = _build_time_behavior_base(
    filtered_resumen,
    value_col="fill_rate_pct",
    valid_cols=["fill_rate_pct"],
    min_reasonable=0,
    max_reasonable=100,
)
prod_df = filtered_resumen.copy()
prod_df["fecha_produccion_dt"] = _coerce_reasonable_dates(prod_df["fecha_produccion"])
prod_df["dias_produccion_a_entrega"] = (prod_df["fecha_entrega_dt"] - prod_df["fecha_produccion_dt"]).dt.days
prod_df = _build_time_behavior_base(
    prod_df,
    value_col="dias_produccion_a_entrega",
    valid_cols=["dias_produccion_a_entrega"],
    min_reasonable=-60,
    max_reasonable=120,
)

_render_time_behavior_chart(
    time_df,
    value_col="dias_captura_a_entrega",
    title="Tiempo de entrega en el tiempo",
    y_label="Días captura → entrega",
)
_render_time_behavior_chart(
    compl_df,
    value_col="fill_rate_pct",
    title="Cumplimiento de pedidos enviados en el tiempo",
    y_label="Cumplimiento (%)",
    y_limits=(0, 105),
    reference_line=100,
    reference_label="100%",
)
_render_time_behavior_chart(
    prod_df,
    value_col="dias_produccion_a_entrega",
    title="Cercanía entre producción y entrega",
    y_label="Días producción → entrega",
    show_zero=True,
    reference_line=0,
    reference_label="mismo día",
)

st.markdown("### Resumen por semana")
week_summary = get_week_summary(filtered_resumen)
if week_summary.empty:
    st.info("No hay resumen semanal para los filtros actuales.")
else:
    week_table = week_summary.rename(columns={"semana": "Semana", "pedidos": "Pedidos", "piezas_enviadas": "Piezas enviadas", "% fill rate": "% fill rate", "mediana_dias": "Mediana días captura→envío"})[["Semana", "Pedidos", "Piezas enviadas", "% fill rate", "Mediana días captura→envío"]]
    st.dataframe(week_table, use_container_width=True, hide_index=True)

st.markdown("### Resumen por pedido")
summary_table = build_summary_table(filtered_resumen)
col_export1, col_export2 = st.columns([1, 1])
with col_export1:
    st.download_button(
        "Descargar resumen por pedido (CSV)",
        data=_to_csv_bytes(summary_table),
        file_name="dashboard_enviados_resumen.csv",
        mime="text/csv",
        use_container_width=True,
    )
with col_export2:
    detail_table = build_line_detail_table(filtered_lineas)
    st.download_button(
        "Descargar detalle por línea (CSV)",
        data=_to_csv_bytes(detail_table),
        file_name="dashboard_enviados_detalle.csv",
        mime="text/csv",
        use_container_width=True,
    )
st.dataframe(summary_table, use_container_width=True, hide_index=True)

with st.expander("Ver detalle por línea enviada", expanded=False):
    st.dataframe(detail_table, use_container_width=True, hide_index=True)

with st.expander("Lectura recomendada", expanded=False):
    st.markdown(
        """
- Usa **Fill rate global** para ver qué proporción del pedido base ya quedó enviada dentro del corte seleccionado.
- **Completos** identifica pedidos cuyo enviado agregado ya cubre prácticamente todo lo pedido; **Parciales** muestra lo que todavía no ha cerrado documentalmente.
- **Tiempo de entrega en el tiempo** ayuda a ver si los días captura→entrega se están estabilizando, empeorando o mejorando con las fechas de entrega.
- **Cumplimiento de pedidos enviados en el tiempo** permite detectar si los pedidos entregados recientemente salen más completos o más parciales.
- **Cercanía entre producción y entrega** muestra qué tan pegada está la entrega a la fecha de producción; mientras más cerca de 0, más próxima estuvo la entrega a la producción.
- El detalle por línea queda disponible para revisar productos específicos cuando un pedido requiere auditoría.
- El **resumen por semana** permite ver rápidamente en qué semanas se concentra el volumen enviado y dónde el fill rate luce más sólido.
        """.strip()
    )
