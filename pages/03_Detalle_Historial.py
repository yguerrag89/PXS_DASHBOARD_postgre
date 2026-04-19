from __future__ import annotations

import pandas as pd
import streamlit as st

from core.db import get_connection, init_db
from core.queries.historial_queries import (
    get_current_pedido_lines,
    get_pedido_history_data,
    search_available_pedidos,
)
from core.transforms.pedido_summary import build_latest_pedido_summary


st.set_page_config(page_title="Detalle e historial", page_icon="📈", layout="wide")
init_db()

st.title("📈 Detalle e historial de pedido")
st.caption("Analiza un pedido a detalle o compara varios pedidos a través de los cortes. La búsqueda incluye pedidos visibles hoy y pedidos que solo existen en historial.")


@st.cache_data(show_spinner=False)
def _load_available_pedidos(search_text: str) -> pd.DataFrame:
    with get_connection() as conn:
        return search_available_pedidos(conn, text=search_text)


def _build_option_label(row: pd.Series) -> str:
    pedido = row.get("pedido_id", "")
    cliente = row.get("cliente", "") or "SIN_CLIENTE"
    semana = row.get("semana", "") or "SIN_SEMANA"
    visible = int(row.get("visible_en_ultimo_corte", 0) or 0)
    cortes_hist = int(row.get("cortes_hist", 0) or 0)
    status = "Visible en último corte" if visible == 1 else "Solo historial"
    return f"{pedido} | {cliente} | {semana} | {status} | cortes={cortes_hist}"


def _format_summary_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Pedido", "Cliente", "Semana", "% completado", "Fecha producción", "Riesgo"])
    out = df.copy()
    out["Pedido"] = out["pedido_id"]
    out["Cliente"] = out["cliente"].fillna(out.get("cliente_programa"))
    out["Semana"] = out["semana_display"]
    out["% completado"] = pd.to_numeric(out.get("porcentaje_completado"), errors="coerce").fillna(0).round(1)
    out["Fecha producción"] = out["fecha_produccion_display"]
    out["Riesgo"] = out["riesgo"]
    return out[["Pedido", "Cliente", "Semana", "% completado", "Fecha producción", "Riesgo"]].copy()


def _format_lines_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Producto", "Cantidad", "Existente", "Faltante", "% línea"])
    out = df.copy()
    out["Producto"] = out["producto"]
    out["Cantidad"] = out["cantidad"]
    out["Existente"] = out["existente"]
    out["Faltante"] = out["faltante"]
    out["% línea"] = pd.to_numeric(out.get("porcentaje_linea"), errors="coerce").fillna(0).round(1)
    return out[["Producto", "Cantidad", "Existente", "Faltante", "% línea"]].copy()


def _format_history_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Pedido", "Fecha corte", "Hora corte", "Cantidad total", "Existente total", "Faltante total", "% completado"])
    out = df.copy()
    out.columns = [
        "Pedido",
        "Fecha corte",
        "Hora corte",
        "Cantidad total",
        "Existente total",
        "Faltante total",
        "% completado",
    ]
    return out


search_text = st.text_input("Buscar por pedido, cliente o semana")
available_df = _load_available_pedidos(search_text)

if available_df.empty:
    st.info("Todavía no hay pedidos disponibles. Primero carga información en la pestaña 'Carga'.")
    st.stop()

visible_count = int(pd.to_numeric(available_df.get("visible_en_ultimo_corte"), errors="coerce").fillna(0).sum())
solo_hist_count = int(len(available_df) - visible_count)
mc1, mc2, mc3 = st.columns(3)
mc1.metric("Resultados encontrados", len(available_df))
mc2.metric("Visibles en último corte", visible_count)
mc3.metric("Solo historial", solo_hist_count)

available_df = available_df.copy()
available_df["label"] = available_df.apply(_build_option_label, axis=1)
label_to_pedido = dict(zip(available_df["label"], available_df["pedido_id"]))
labels = available_df["label"].tolist()

mode = st.radio("Modo de selección", ["Un pedido", "Varios pedidos"], horizontal=True)
selected_pedidos: list[str] = []

if mode == "Un pedido":
    selected_label = st.selectbox("Selecciona pedido", options=labels)
    if selected_label:
        selected_pedidos = [label_to_pedido[selected_label]]
else:
    selected_labels = st.multiselect(
        "Selecciona pedidos",
        options=labels,
        default=[],
        help="No se seleccionan pedidos automáticamente para evitar comparaciones arbitrarias.",
    )
    selected_pedidos = [label_to_pedido[label] for label in selected_labels]

if not selected_pedidos:
    st.info("Selecciona al menos un pedido para ver el historial.")
    st.stop()

with get_connection() as conn:
    latest_summary = build_latest_pedido_summary(conn)
    history_df = get_pedido_history_data(conn, selected_pedidos)

selected_summary = latest_summary[latest_summary["pedido_id"].isin(selected_pedidos)].copy()
selected_summary = selected_summary.sort_values(["es_retrasado", "riesgo", "porcentaje_completado", "pedido_id"], ascending=[False, True, True, True])

history_limit = st.selectbox("Mostrar en historial", options=["Todos los cortes", "Últimos 5 cortes", "Últimos 10 cortes"], index=0)
if not history_df.empty and history_limit != "Todos los cortes":
    unique_cortes = sorted(history_df["corte_id"].dropna().unique().tolist())
    keep_n = 5 if "5" in history_limit else 10
    keep_cortes = set(unique_cortes[-keep_n:])
    history_df = history_df[history_df["corte_id"].isin(keep_cortes)].copy()

summary_tab, history_tab, detail_tab = st.tabs(["Resumen actual", "Historial", "Detalle por líneas"])

with summary_tab:
    st.subheader("Resumen actual")
    if len(selected_pedidos) == 1:
        row = selected_summary.iloc[0] if not selected_summary.empty else None
        if row is None:
            st.warning("El pedido seleccionado no aparece en el último corte activo. Aun así puedes revisar su historial en los cortes anteriores.")
        else:
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Pedido", row["pedido_id"])
            c2.metric("Cliente", row.get("cliente") or row.get("cliente_programa") or "-")
            c3.metric("Semana", row.get("semana_display") or "-")
            c4.metric("% completado", f"{row.get('porcentaje_completado', 0):.1f}%")
            c5.metric("Fecha producción", row.get("fecha_produccion_display") or "-")
            c6.metric("Riesgo", row.get("riesgo") or "-")

            with st.expander("Contexto del pedido", expanded=True):
                cc1, cc2 = st.columns(2)
                cc1.write(f"**Fecha logística:** {row.get('fecha_logistica') or 'SIN_FECHA'}")
                cc1.write(f"**Estado:** {row.get('estado') or '-'}")
                cc2.write(f"**Observación / inconveniente:** {row.get('observacion_inconveniente') or '-'}")
    else:
        st.caption(f"Pedidos seleccionados para comparar: {len(selected_pedidos)}")
        st.dataframe(_format_summary_for_display(selected_summary), use_container_width=True, hide_index=True)

with history_tab:
    metric_choice = st.radio("Métrica del historial", ["% completamiento", "Existencias"], horizontal=True)
    metric_col = "porcentaje_completado" if metric_choice == "% completamiento" else "existente_total"

    st.subheader("Historial visual")
    if history_df.empty:
        st.info("No hay historial disponible para los pedidos seleccionados.")
    else:
        chart_df = history_df.copy()
        if "corte_label" not in chart_df.columns:
            chart_df["fecha_hora_corte"] = chart_df["fecha_corte"].fillna("").astype(str) + " " + chart_df["hora_corte"].fillna("").astype(str)
            chart_df["fecha_hora_corte"] = chart_df["fecha_hora_corte"].str.strip()
            chart_df["corte_label"] = chart_df["fecha_hora_corte"] + " | C" + chart_df["corte_id"].astype(str)
        chart_df = chart_df.sort_values(["corte_id", "pedido_id"])

        chart_df = (
            chart_df.groupby(["corte_label", "pedido_id"], as_index=False)
            .agg(
                corte_id=("corte_id", "max"),
                fecha_corte=("fecha_corte", "last"),
                hora_corte=("hora_corte", "last"),
                cantidad_total=("cantidad_total", "last"),
                existente_total=("existente_total", "last"),
                faltante_total=("faltante_total", "last"),
                porcentaje_completado=("porcentaje_completado", "last"),
            )
            .sort_values(["fecha_corte", "hora_corte", "pedido_id", "corte_id"])
            .reset_index(drop=True)
        )

        pivot_df = chart_df.pivot_table(
            index="corte_label",
            columns="pedido_id",
            values=metric_col,
            aggfunc="last",
        ).sort_index()
        st.line_chart(pivot_df)
        st.caption("La gráfica muestra la evolución del pedido en los cortes disponibles dentro del rango seleccionado.")

        st.subheader("Tabla histórica")
        history_table = chart_df[[
            "pedido_id",
            "fecha_corte",
            "hora_corte",
            "cantidad_total",
            "existente_total",
            "faltante_total",
            "porcentaje_completado",
        ]].copy()
        st.dataframe(_format_history_table(history_table), use_container_width=True, hide_index=True)

with detail_tab:
    if len(selected_pedidos) == 1:
        st.subheader("Detalle actual por líneas")
        with get_connection() as conn:
            lines_df = get_current_pedido_lines(conn, selected_pedidos[0])
        if lines_df.empty:
            st.info("No hay líneas activas para este pedido en el último corte.")
        else:
            st.dataframe(_format_lines_table(lines_df), use_container_width=True, hide_index=True)
    else:
        st.info("El detalle por líneas se muestra cuando seleccionas un solo pedido.")
