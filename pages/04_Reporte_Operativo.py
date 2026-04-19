from __future__ import annotations

import io
import math
import textwrap

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import streamlit as st

from core.db import get_connection, init_db, list_pxs_cortes, get_latest_corte_id, get_previous_active_corte_id
from core.queries.reporte_queries import (
    GROUP_BACKLOG,
    GROUP_OBJECTIVE,
    get_operational_report_payload,
)
from core.queries.historial_queries import get_pedido_history_data

try:
    from core.report_pdf import build_operational_report_pdf
    PDF_AVAILABLE = True
    PDF_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    build_operational_report_pdf = None
    PDF_AVAILABLE = False
    PDF_IMPORT_ERROR = str(e)


st.set_page_config(page_title="Reporte operativo", page_icon="📋", layout="wide")
init_db()

st.title("📋 Reporte operativo posterior a entrada")
st.caption(
    "Este reporte está diseñado para revisar el efecto de una entrada sobre la semana objetivo y, si decides incluirlo, sobre el arrastre pendiente de semanas anteriores."
)


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def _split_label(pedido: str, cliente: str, width: int = 18) -> str:
    pedido_txt = str(pedido or "")
    cliente_txt = textwrap.shorten(str(cliente or ""), width=width, placeholder="…")
    return f"{pedido_txt}\n{cliente_txt}" if cliente_txt else pedido_txt


def _history_series_label(pedido: str, cliente: str, width: int = 26) -> str:
    pedido_txt = str(pedido or "").strip()
    cliente_txt = textwrap.shorten(str(cliente or "").strip(), width=width, placeholder="…")
    return f"{pedido_txt} {cliente_txt}".strip() if cliente_txt else pedido_txt


def _compute_stacked_label_positions(values: list[float], *, min_gap: float = 4.0, lower: float = 2.0, upper: float = 98.0) -> list[float]:
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    adjusted: list[float] = []
    for _, value in indexed:
        pos = max(lower, min(upper, float(value)))
        if adjusted and pos - adjusted[-1] < min_gap:
            pos = adjusted[-1] + min_gap
        adjusted.append(min(pos, upper))
    for i in range(len(adjusted) - 2, -1, -1):
        if adjusted[i + 1] - adjusted[i] < min_gap:
            adjusted[i] = max(lower, adjusted[i + 1] - min_gap)
    result = [0.0] * len(values)
    for (original_idx, _), pos in zip(indexed, adjusted):
        result[original_idx] = pos
    return result


def _normalize_display_text(text: str) -> str:
    if not text:
        return text
    replacements = [
        ("completamiento ponderado", "cumplimiento ponderado"),
        ("Completamiento ponderado", "Cumplimiento ponderado"),
        ("completamiento", "cumplimiento"),
        ("Completamiento", "Cumplimiento"),
    ]
    output = text
    for old, new in replacements:
        output = output.replace(old, new)
    return output


def _balanced_chunk_sizes(n_items: int, target_chunk_size: int) -> list[int]:
    if n_items <= 0:
        return []
    if n_items <= target_chunk_size:
        return [n_items]
    n_chunks = math.ceil(n_items / target_chunk_size)
    base = n_items // n_chunks
    remainder = n_items % n_chunks
    sizes = [base + 1 if i < remainder else base for i in range(n_chunks)]
    return [s for s in sizes if s > 0]


def _numeric_flag_series(df: pd.DataFrame, column: str, default: int = 0) -> pd.Series:
    if column in df.columns:
        source = df[column]
    else:
        source = pd.Series([default] * len(df), index=df.index)
    return pd.to_numeric(source, errors="coerce").fillna(default).astype(int)


def _build_pct_chart(df: pd.DataFrame, chunk_size: int = 12) -> plt.Figure | None:
    if df.empty:
        return None

    plot_df = df.copy().reset_index(drop=True)
    sizes = _balanced_chunk_sizes(len(plot_df), chunk_size)
    chunks: list[pd.DataFrame] = []
    start = 0
    for size in sizes:
        end = start + size
        chunks.append(plot_df.iloc[start:end].copy())
        start = end

    n_chunks = len(chunks)
    max_chunk = max(len(chunk) for chunk in chunks)
    fig_width = max(13, min(22, max_chunk * 1.35))
    fig_height = max(6.0, n_chunks * 5.2)

    fig, axes = plt.subplots(n_chunks, 1, figsize=(fig_width, fig_height), squeeze=False)
    axes = axes.flatten().tolist()

    before_color = "#94A3B8"
    after_color = "#2563EB"
    sent_color = "#F59E0B"

    for idx, (ax, chunk) in enumerate(zip(axes, chunks), start=1):
        labels = [_split_label(r.get("pedido_id", ""), r.get("cliente", ""), width=18) for _, r in chunk.iterrows()]
        before_vals = pd.to_numeric(chunk.get("pct_antes"), errors="coerce").fillna(0).clip(lower=0, upper=100)
        after_vals = pd.to_numeric(chunk.get("porcentaje_completado"), errors="coerce").fillna(0).clip(lower=0, upper=100)
        sent_mask = _numeric_flag_series(chunk, "es_enviado_periodo", default=0) == 1

        x = list(range(len(chunk)))
        width = 0.36
        after_colors = [sent_color if is_sent else after_color for is_sent in sent_mask.tolist()]

        ax.bar([p - width / 2 for p in x], before_vals, width=width, color=before_color, label="% inicial")
        ax.bar([p + width / 2 for p in x], after_vals, width=width, color=after_colors, label="% final")

        ax.set_ylim(0, 100)
        ax.set_ylabel("% cumpl.")
        if n_chunks == 1:
            ax.set_title("Cumplimiento inicial vs final de pedidos en el alcance")
        else:
            ax.set_title(f"Cumplimiento inicial vs final del alcance · bloque {idx} de {n_chunks}")

        fontsize = 8 if len(chunk) <= 10 else 7.2
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=fontsize)
        ax.grid(axis="y", alpha=0.3)

        for pos, before, after in zip(x, before_vals.tolist(), after_vals.tolist()):
            delta = after - before
            ax.text(pos + width / 2, min(after + 1.8, 99), f"{after:.1f}\nΔ{delta:+.1f}", ha="center", va="bottom", fontsize=6.8)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=before_color),
            plt.Rectangle((0, 0), 1, 1, color=after_color),
            plt.Rectangle((0, 0), 1, 1, color=sent_color),
        ]
        ax.legend(handles, ["% inicial", "% final", "% final (pedido enviado)"], loc="upper left", fontsize=7.5)

    fig.subplots_adjust(bottom=0.16, hspace=0.55)
    return fig


def _build_impact_chart(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    scale_mode: str,
    manual_upper: float | None = None,
    top_n: int | None = None,
) -> tuple[plt.Figure | None, bool]:
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return None, False

    plot_df = df.copy()
    if top_n is not None:
        plot_df = plot_df.head(top_n)

    labels = plot_df[x_col].fillna("SIN_DATO").astype(str).map(lambda v: textwrap.shorten(v, width=30, placeholder="…")).tolist()
    values = pd.to_numeric(plot_df[y_col], errors="coerce").fillna(0)
    sent_mask = _numeric_flag_series(plot_df, "es_enviado_periodo", default=0) == 1
    bar_colors = ["#F59E0B" if is_sent else ("#2563EB" if val >= 0 else "#DC2626") for val, is_sent in zip(values.tolist(), sent_mask.tolist())]

    use_horizontal = len(plot_df) > 8 or max((len(label) for label in labels), default=0) > 16
    clipped = False
    min_val = float(values.min()) if len(values) else 0.0
    max_val = float(values.max()) if len(values) else 0.0

    if use_horizontal:
        fig_height = max(6.2, min(18.5, 0.42 * len(plot_df) + 3.2))
        fig, ax = plt.subplots(figsize=(13.8, fig_height))
        positions = list(range(len(plot_df)))
        ax.barh(positions, values, color=bar_colors, height=0.58)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.invert_yaxis()
        ax.set_xlabel("Piezas con cambio observado", fontsize=10.0)
        ax.set_title(title, fontsize=11.0)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9.0)
        ax.axvline(0, linewidth=1, color="#475569", alpha=0.7)

        if scale_mode == "Logarítmica":
            if not values.empty:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlabel("Piezas con cambio observado (escala logarítmica)")
        elif scale_mode == "Zoom manual":
            upper = float(manual_upper or 0)
            if upper > 0:
                ax.set_xlim(-upper, upper)
                clipped = bool((values.abs() > upper).any())
                if clipped:
                    ax.axvline(upper, linestyle="--", linewidth=1, alpha=0.6)
                    ax.axvline(-upper, linestyle="--", linewidth=1, alpha=0.6)
        else:
            lower = min_val * 1.12 if min_val < 0 else -1.0
            upper = max_val * 1.12 if max_val > 0 else 1.0
            ax.set_xlim(lower, upper)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    else:
        fig, ax = plt.subplots(figsize=(max(10, len(plot_df) * 1.05), 6.1))
        ax.bar(range(len(plot_df)), values, color=bar_colors, width=0.72)
        ax.set_ylabel("Piezas con cambio observado", fontsize=10.0)
        ax.set_title(title, fontsize=11.0)
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=9.0)
        ax.tick_params(axis="y", labelsize=9.0)
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0, linewidth=1, color="#475569", alpha=0.7)

        if scale_mode == "Logarítmica":
            if not values.empty:
                ax.set_yscale("symlog", linthresh=1)
                ax.set_ylabel("Piezas con cambio observado (escala logarítmica)")
        elif scale_mode == "Zoom manual":
            upper = float(manual_upper or 0)
            if upper > 0:
                ax.set_ylim(-upper, upper)
                clipped = bool((values.abs() > upper).any())
                if clipped:
                    ax.axhline(upper, linestyle="--", linewidth=1, alpha=0.6)
                    ax.axhline(-upper, linestyle="--", linewidth=1, alpha=0.6)

    fig.tight_layout()
    return fig, clipped


def _format_monitor_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[
            "Grupo", "Pedido", "Cliente", "Semana", "Fecha producción", "Fecha logística",
            "Cantidad pedida", "Existente antes", "Existente después", "Cambio existente",
            "% antes", "% después", "Faltante actual", "Estado", "Observación",
        ])
    out = df.copy()
    out["Grupo"] = out["group_reporte_display"].fillna(out.get("group_reporte", ""))
    out["Pedido"] = out["pedido_id"]
    out["Cliente"] = out["cliente"].fillna("")
    out["Semana"] = out["semana_display"].fillna("SIN_PROGRAMA")
    out["Fecha producción"] = out["fecha_produccion_display"].fillna("SIN_FECHA")
    out["Fecha logística"] = out["fecha_logistica_display"].fillna("SIN_FECHA")
    out["Cantidad pedida"] = pd.to_numeric(out["cantidad_total"], errors="coerce").fillna(0).round(1)
    out["Existente antes"] = pd.to_numeric(out["existente_antes"], errors="coerce").fillna(0).round(1)
    out["Existente después"] = pd.to_numeric(out["existente_total"], errors="coerce").fillna(0).round(1)
    out["Cambio existente"] = pd.to_numeric(out["delta_existente"], errors="coerce").fillna(0).round(1)
    out["% antes"] = pd.to_numeric(out["pct_antes"], errors="coerce").fillna(0).round(1)
    out["% después"] = pd.to_numeric(out["porcentaje_completado"], errors="coerce").fillna(0).round(1)
    out["Faltante actual"] = pd.to_numeric(out["faltante_total"], errors="coerce").fillna(0).round(1)
    out["Estado"] = out["estado"].fillna("")
    out.loc[_numeric_flag_series(out, "es_enviado_periodo", default=0) == 1, "Estado"] = "ENVIADO"
    out["Observación"] = out["observacion_operativa"].fillna("")
    return out[[
        "Grupo", "Pedido", "Cliente", "Semana", "Fecha producción", "Fecha logística",
        "Cantidad pedida", "Existente antes", "Existente después", "Cambio existente",
        "% antes", "% después", "Faltante actual", "Estado", "Observación",
    ]].copy()


def _format_cobertura_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[
            "Grupo", "Pedido", "Semana", "Cliente", "Producto", "Existente línea antes", "Existente línea después",
            "Cambio observado", "Cantidad línea actual", "% línea después", "% del pedido cubierto por este cambio",
        ])
    out = df.copy()
    out["Grupo"] = out["group_reporte_display"].fillna(out.get("group_reporte", ""))
    out["Pedido"] = out["pedido_id"].fillna("SIN_PEDIDO")
    out["Semana"] = out["semana_display"].fillna("SIN_PROGRAMA")
    out["Cliente"] = out["cliente"].fillna("")
    out["Producto"] = out["producto_display"].fillna("")
    out["Existente línea antes"] = pd.to_numeric(out["existente_antes_linea"], errors="coerce").fillna(0).round(1)
    out["Existente línea después"] = pd.to_numeric(out["existente_despues_linea"], errors="coerce").fillna(0).round(1)
    out["Cambio observado"] = pd.to_numeric(out["incremento_observado"], errors="coerce").fillna(0).round(1)
    out["Cantidad línea actual"] = pd.to_numeric(out["cantidad_linea_actual"], errors="coerce").fillna(0).round(1)
    out["% línea después"] = pd.to_numeric(out["pct_linea_despues"], errors="coerce").fillna(0).round(1)
    out["% del pedido cubierto por este cambio"] = pd.to_numeric(out["pct_pedido_cubierto_por_cambio"], errors="coerce").fillna(0).round(1)
    out["_abs_cambio"] = out["Cambio observado"].abs()
    out = out.sort_values(by=["Grupo", "Pedido", "_abs_cambio", "Producto"], ascending=[True, True, False, True]).reset_index(drop=True)
    out = out[[
        "Grupo", "Pedido", "Semana", "Cliente", "Producto", "Existente línea antes", "Existente línea después",
        "Cambio observado", "Cantidad línea actual", "% línea después", "% del pedido cubierto por este cambio",
    ]].copy()
    return out



def _format_corte_short_label(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        dt = pd.to_datetime(text)
        return dt.strftime("%d-%m %H:%M")
    except Exception:
        return text


def _load_period_history(
    conn,
    monitor_df: pd.DataFrame,
    *,
    compare_corte_id: int | None,
    current_corte_id: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    empty_scores = pd.DataFrame(columns=[
        "pedido_id", "cliente", "group_reporte_display", "es_enviado_periodo",
        "movement_score", "movement_events", "npoints", "unique_pct", "last_pct", "last_label_short",
    ])
    if monitor_df.empty or compare_corte_id is None or current_corte_id is None:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes = pd.read_sql_query(
        """
        SELECT id AS corte_id, fecha_corte, hora_corte, COALESCE(is_active, 1) AS is_active
        FROM pxs_cortes
        """,
        conn,
    )
    if cortes.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes["fecha_hora_corte"] = (cortes["fecha_corte"].fillna("") + " " + cortes["hora_corte"].fillna("")).str.strip()
    cortes["ts"] = pd.to_datetime(cortes["fecha_hora_corte"], errors="coerce")
    cortes = cortes[pd.to_numeric(cortes["is_active"], errors="coerce").fillna(1).astype(int) == 1].copy()

    compare_match = cortes[cortes["corte_id"] == int(compare_corte_id)]
    current_match = cortes[cortes["corte_id"] == int(current_corte_id)]
    if compare_match.empty or current_match.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    compare_ts = compare_match["ts"].iloc[0]
    current_ts = current_match["ts"].iloc[0]
    if pd.isna(compare_ts) or pd.isna(current_ts):
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    start_ts, end_ts = sorted([compare_ts, current_ts])
    cortes_periodo = cortes[(cortes["ts"] >= start_ts) & (cortes["ts"] <= end_ts)].copy()
    cortes_periodo = cortes_periodo.sort_values(["ts", "corte_id"]).reset_index(drop=True)
    if cortes_periodo.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores
    cortes_periodo["corte_label_short"] = cortes_periodo["fecha_hora_corte"].map(_format_corte_short_label)

    pedido_ids = monitor_df["pedido_id"].dropna().astype(str).unique().tolist()
    if not pedido_ids:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = get_pedido_history_data(conn, pedido_ids)
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = history_df[history_df["corte_id"].isin(cortes_periodo["corte_id"])].copy()
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    meta_cols = ["pedido_id", "cliente", "group_reporte_display", "group_reporte", "es_enviado_periodo"]
    pedido_meta = monitor_df[meta_cols].drop_duplicates(subset=["pedido_id"]).copy()
    history_df = history_df.merge(
        pedido_meta,
        on="pedido_id",
        how="left",
        suffixes=("", "_scope"),
    )
    if "cliente_scope" in history_df.columns:
        history_df["cliente"] = history_df["cliente_scope"].fillna(history_df["cliente"])
        history_df = history_df.drop(columns=["cliente_scope"])
    history_df = history_df.merge(
        cortes_periodo[["corte_id", "ts", "corte_label_short"]],
        on="corte_id",
        how="left",
    )
    history_df["porcentaje_completado"] = pd.to_numeric(history_df["porcentaje_completado"], errors="coerce").fillna(0)
    history_df["existente_total"] = pd.to_numeric(history_df["existente_total"], errors="coerce").fillna(0)
    history_df["es_enviado_periodo"] = pd.to_numeric(history_df["es_enviado_periodo"], errors="coerce").fillna(0).astype(int)
    history_df = history_df.sort_values(["pedido_id", "ts", "corte_id"]).reset_index(drop=True)

    score_rows = []
    for pedido_id, grp in history_df.groupby("pedido_id", dropna=False):
        grp = grp.sort_values(["ts", "corte_id"]).reset_index(drop=True)
        existente = grp["existente_total"].tolist()
        movement_score = 0.0
        if existente:
            prev = existente[0]
            movement_score += abs(prev)
            for val in existente[1:]:
                movement_score += abs(val - prev)
                prev = val
            if int(grp["es_enviado_periodo"].iloc[0]) == 1:
                movement_score += abs(existente[-1])
        diffs = grp["existente_total"].diff().fillna(grp["existente_total"]).abs()
        movement_events = int((diffs > 0).sum())
        score_rows.append({
            "pedido_id": pedido_id,
            "cliente": grp["cliente"].iloc[0],
            "group_reporte_display": grp["group_reporte_display"].iloc[0],
            "es_enviado_periodo": int(grp["es_enviado_periodo"].iloc[0]),
            "movement_score": round(float(movement_score), 1),
            "movement_events": movement_events,
            "npoints": int(len(grp)),
            "unique_pct": int(pd.Series(grp["porcentaje_completado"]).nunique()),
            "last_pct": round(float(grp["porcentaje_completado"].iloc[-1]), 1),
            "last_label_short": grp["corte_label_short"].iloc[-1],
        })
    scores_df = pd.DataFrame(score_rows)
    if not scores_df.empty:
        scores_df = scores_df.sort_values(["movement_score", "pedido_id"], ascending=[False, True]).reset_index(drop=True)
    return history_df, cortes_periodo, scores_df


def _build_history_top_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    sent_only: bool,
    top_n: int = 5,
) -> tuple[plt.Figure | None, str, pd.DataFrame]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay suficiente información histórica en el periodo para construir esta gráfica.", pd.DataFrame()

    work_scores = scores_df[scores_df["es_enviado_periodo"] == (1 if sent_only else 0)].copy()
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if sent_only:
        work_scores = work_scores[
            (pd.to_numeric(work_scores.get("movement_events"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("unique_pct"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("npoints"), errors="coerce").fillna(0) >= 2)
        ].copy()
    if work_scores.empty:
        if sent_only:
            return None, "No hay suficientes cortes activos observados para construir una trayectoria legible de pedidos enviados en este periodo.", pd.DataFrame()
        return None, "No hay pedidos que cumplan este criterio dentro del periodo seleccionado.", pd.DataFrame()

    selected = work_scores.head(top_n).copy()
    selected_ids = selected["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    order_map = {pid: idx for idx, pid in enumerate(selected_ids)}
    plot_df["_order"] = plot_df["pedido_id"].map(order_map)
    plot_df = plot_df.sort_values(["_order", "ts", "corte_id"]).reset_index(drop=True)
    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()

    fig, ax = plt.subplots(figsize=(15.2, 7.2))
    end_positions: list[dict[str, float | str]] = []
    max_x = max(len(x_labels) - 1, 0)
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].copy()
        if grp.empty:
            continue
        grp = grp.sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        if not xs:
            continue
        cliente = str(grp["cliente"].iloc[0] if "cliente" in grp.columns else "")
        line, = ax.plot(xs, ys, marker="o", linewidth=2.1, markersize=4.5)
        if sent_only:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=65, zorder=4, color=line.get_color())
        end_positions.append({
            "pedido_id": str(pedido_id),
            "cliente": cliente,
            "x": float(xs[-1]),
            "y": float(ys[-1]),
            "color": line.get_color(),
        })
        max_x = max(max_x, xs[-1])

    if not end_positions:
        return None, "No hay suficientes puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    adjusted_y = _compute_stacked_label_positions([float(item["y"]) for item in end_positions], min_gap=4.0)
    label_x = max_x + 0.55
    for item, y_label in zip(end_positions, adjusted_y):
        ax.plot([item["x"], label_x - 0.05], [item["y"], y_label], linewidth=0.8, alpha=0.6, color=item["color"])
        ax.text(
            label_x,
            y_label,
            _history_series_label(str(item["pedido_id"]), str(item["cliente"]), width=28),
            fontsize=7.4,
            va="center",
            ha="left",
            color=item["color"],
        )

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.2, label_x + 2.3)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Top 5 pedidos enviados con mayor movimiento" if sent_only else "Top 5 pedidos activos con mayor movimiento")
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.77, bottom=0.16, top=0.90)

    if sent_only:
        note = "Se muestran los pedidos enviados del periodo con mayor movimiento acumulado y con historial suficiente para formar una trayectoria legible. La línea termina en su último corte activo observado y el marcador X indica el cierre por envío."
    else:
        note = "Se muestran los pedidos que permanecen activos al cierre del periodo y que tuvieron mayor movimiento acumulado entre los cortes intermedios."
    return fig, note, selected


def _build_history_filtered_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    selected_state: str,
    top_n: int | None,
) -> tuple[plt.Figure | None, str]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay información histórica suficiente para este periodo."
    work_scores = scores_df.copy()
    if selected_state == "Solo activos":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 0]
    elif selected_state == "Solo enviados":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 1]
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if work_scores.empty:
        return None, "No hay pedidos con movimiento para el filtro seleccionado."
    if top_n is not None:
        work_scores = work_scores.head(top_n).copy()
    selected_ids = work_scores["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para el filtro seleccionado."

    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()
    fig_height = max(6.2, min(11.5, 4.8 + 0.18 * len(selected_ids)))
    fig, ax = plt.subplots(figsize=(15, fig_height))
    sent_lookup = {str(r["pedido_id"]): int(r["es_enviado_periodo"]) for _, r in work_scores.iterrows()}
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.0, label=str(pedido_id))
        if sent_lookup.get(str(pedido_id), 0) == 1 and xs:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=50, zorder=4)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Historial de pedidos con movimiento en el periodo")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.2, borderaxespad=0.0)
    fig.tight_layout()
    note = "La selección se ordena por movimiento acumulado absoluto entre cortes. Los pedidos enviados se marcan con X en su último corte activo observado."
    return fig, note


with get_connection() as conn:
    cortes_rows = list_pxs_cortes(conn, include_inactive=False)
    latest_default = get_latest_corte_id(conn)

if not cortes_rows:
    st.info("Todavía no hay cortes activos cargados. Ve primero a la pestaña 'Carga'.")
    st.stop()

cut_options = []
for row in cortes_rows:
    cut_options.append({
        "id": int(row["id"]),
        "label": f"{row['fecha_corte']} {row['hora_corte']} | C{row['id']} | {row['nombre_archivo']}",
    })
cut_index_by_id = {opt["id"]: idx for idx, opt in enumerate(cut_options)}


def _format_corte_short_label(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        dt = pd.to_datetime(text)
        return dt.strftime("%d-%m %H:%M")
    except Exception:
        return text


def _load_period_history(
    conn,
    monitor_df: pd.DataFrame,
    *,
    compare_corte_id: int | None,
    current_corte_id: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    empty_scores = pd.DataFrame(columns=[
        "pedido_id", "cliente", "group_reporte_display", "es_enviado_periodo",
        "movement_score", "movement_events", "npoints", "unique_pct", "last_pct", "last_label_short",
    ])
    if monitor_df.empty or compare_corte_id is None or current_corte_id is None:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes = pd.read_sql_query(
        """
        SELECT id AS corte_id, fecha_corte, hora_corte, COALESCE(is_active, 1) AS is_active
        FROM pxs_cortes
        """,
        conn,
    )
    if cortes.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes["fecha_hora_corte"] = (cortes["fecha_corte"].fillna("") + " " + cortes["hora_corte"].fillna("")).str.strip()
    cortes["ts"] = pd.to_datetime(cortes["fecha_hora_corte"], errors="coerce")
    cortes = cortes[pd.to_numeric(cortes["is_active"], errors="coerce").fillna(1).astype(int) == 1].copy()

    compare_match = cortes[cortes["corte_id"] == int(compare_corte_id)]
    current_match = cortes[cortes["corte_id"] == int(current_corte_id)]
    if compare_match.empty or current_match.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    compare_ts = compare_match["ts"].iloc[0]
    current_ts = current_match["ts"].iloc[0]
    if pd.isna(compare_ts) or pd.isna(current_ts):
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    start_ts, end_ts = sorted([compare_ts, current_ts])
    cortes_periodo = cortes[(cortes["ts"] >= start_ts) & (cortes["ts"] <= end_ts)].copy()
    cortes_periodo = cortes_periodo.sort_values(["ts", "corte_id"]).reset_index(drop=True)
    if cortes_periodo.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores
    cortes_periodo["corte_label_short"] = cortes_periodo["fecha_hora_corte"].map(_format_corte_short_label)

    pedido_ids = monitor_df["pedido_id"].dropna().astype(str).unique().tolist()
    if not pedido_ids:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = get_pedido_history_data(conn, pedido_ids)
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = history_df[history_df["corte_id"].isin(cortes_periodo["corte_id"])].copy()
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    meta_cols = ["pedido_id", "cliente", "group_reporte_display", "group_reporte", "es_enviado_periodo"]
    pedido_meta = monitor_df[meta_cols].drop_duplicates(subset=["pedido_id"]).copy()
    history_df = history_df.merge(
        pedido_meta,
        on="pedido_id",
        how="left",
        suffixes=("", "_scope"),
    )
    if "cliente_scope" in history_df.columns:
        history_df["cliente"] = history_df["cliente_scope"].fillna(history_df["cliente"])
        history_df = history_df.drop(columns=["cliente_scope"])
    history_df = history_df.merge(
        cortes_periodo[["corte_id", "ts", "corte_label_short"]],
        on="corte_id",
        how="left",
    )
    history_df["porcentaje_completado"] = pd.to_numeric(history_df["porcentaje_completado"], errors="coerce").fillna(0)
    history_df["existente_total"] = pd.to_numeric(history_df["existente_total"], errors="coerce").fillna(0)
    history_df["es_enviado_periodo"] = pd.to_numeric(history_df["es_enviado_periodo"], errors="coerce").fillna(0).astype(int)
    history_df = history_df.sort_values(["pedido_id", "ts", "corte_id"]).reset_index(drop=True)

    score_rows = []
    for pedido_id, grp in history_df.groupby("pedido_id", dropna=False):
        grp = grp.sort_values(["ts", "corte_id"]).reset_index(drop=True)
        existente = grp["existente_total"].tolist()
        movement_score = 0.0
        if existente:
            prev = existente[0]
            movement_score += abs(prev)
            for val in existente[1:]:
                movement_score += abs(val - prev)
                prev = val
            if int(grp["es_enviado_periodo"].iloc[0]) == 1:
                movement_score += abs(existente[-1])
        diffs = grp["existente_total"].diff().fillna(grp["existente_total"]).abs()
        movement_events = int((diffs > 0).sum())
        score_rows.append({
            "pedido_id": pedido_id,
            "cliente": grp["cliente"].iloc[0],
            "group_reporte_display": grp["group_reporte_display"].iloc[0],
            "es_enviado_periodo": int(grp["es_enviado_periodo"].iloc[0]),
            "movement_score": round(float(movement_score), 1),
            "movement_events": movement_events,
            "npoints": int(len(grp)),
            "unique_pct": int(pd.Series(grp["porcentaje_completado"]).nunique()),
            "last_pct": round(float(grp["porcentaje_completado"].iloc[-1]), 1),
            "last_label_short": grp["corte_label_short"].iloc[-1],
        })
    scores_df = pd.DataFrame(score_rows)
    if not scores_df.empty:
        scores_df = scores_df.sort_values(["movement_score", "pedido_id"], ascending=[False, True]).reset_index(drop=True)
    return history_df, cortes_periodo, scores_df


def _build_history_top_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    sent_only: bool,
    top_n: int = 5,
) -> tuple[plt.Figure | None, str, pd.DataFrame]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay suficiente información histórica en el periodo para construir esta gráfica.", pd.DataFrame()

    work_scores = scores_df[scores_df["es_enviado_periodo"] == (1 if sent_only else 0)].copy()
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if sent_only:
        work_scores = work_scores[
            (pd.to_numeric(work_scores.get("movement_events"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("unique_pct"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("npoints"), errors="coerce").fillna(0) >= 2)
        ].copy()
    if work_scores.empty:
        if sent_only:
            return None, "No hay suficientes cortes activos observados para construir una trayectoria legible de pedidos enviados en este periodo.", pd.DataFrame()
        return None, "No hay pedidos que cumplan este criterio dentro del periodo seleccionado.", pd.DataFrame()

    selected = work_scores.head(top_n).copy()
    selected_ids = selected["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    order_map = {pid: idx for idx, pid in enumerate(selected_ids)}
    plot_df["_order"] = plot_df["pedido_id"].map(order_map)
    plot_df = plot_df.sort_values(["_order", "ts", "corte_id"]).reset_index(drop=True)
    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()

    fig, ax = plt.subplots(figsize=(15.2, 7.2))
    end_positions: list[dict[str, float | str]] = []
    max_x = max(len(x_labels) - 1, 0)
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].copy()
        if grp.empty:
            continue
        grp = grp.sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        if not xs:
            continue
        cliente = str(grp["cliente"].iloc[0] if "cliente" in grp.columns else "")
        line, = ax.plot(xs, ys, marker="o", linewidth=2.1, markersize=4.5)
        if sent_only:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=65, zorder=4, color=line.get_color())
        end_positions.append({
            "pedido_id": str(pedido_id),
            "cliente": cliente,
            "x": float(xs[-1]),
            "y": float(ys[-1]),
            "color": line.get_color(),
        })
        max_x = max(max_x, xs[-1])

    if not end_positions:
        return None, "No hay suficientes puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    adjusted_y = _compute_stacked_label_positions([float(item["y"]) for item in end_positions], min_gap=4.0)
    label_x = max_x + 0.55
    for item, y_label in zip(end_positions, adjusted_y):
        ax.plot([item["x"], label_x - 0.05], [item["y"], y_label], linewidth=0.8, alpha=0.6, color=item["color"])
        ax.text(
            label_x,
            y_label,
            _history_series_label(str(item["pedido_id"]), str(item["cliente"]), width=28),
            fontsize=7.4,
            va="center",
            ha="left",
            color=item["color"],
        )

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.2, label_x + 2.3)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Top 5 pedidos enviados con mayor movimiento" if sent_only else "Top 5 pedidos activos con mayor movimiento")
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.77, bottom=0.16, top=0.90)

    if sent_only:
        note = "Se muestran los pedidos enviados del periodo con mayor movimiento acumulado y con historial suficiente para formar una trayectoria legible. La línea termina en su último corte activo observado y el marcador X indica el cierre por envío."
    else:
        note = "Se muestran los pedidos que permanecen activos al cierre del periodo y que tuvieron mayor movimiento acumulado entre los cortes intermedios."
    return fig, note, selected


def _build_history_filtered_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    selected_state: str,
    top_n: int | None,
) -> tuple[plt.Figure | None, str]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay información histórica suficiente para este periodo."
    work_scores = scores_df.copy()
    if selected_state == "Solo activos":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 0]
    elif selected_state == "Solo enviados":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 1]
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if work_scores.empty:
        return None, "No hay pedidos con movimiento para el filtro seleccionado."
    if top_n is not None:
        work_scores = work_scores.head(top_n).copy()
    selected_ids = work_scores["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para el filtro seleccionado."

    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()
    fig_height = max(6.2, min(11.5, 4.8 + 0.18 * len(selected_ids)))
    fig, ax = plt.subplots(figsize=(15, fig_height))
    sent_lookup = {str(r["pedido_id"]): int(r["es_enviado_periodo"]) for _, r in work_scores.iterrows()}
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.0, label=str(pedido_id))
        if sent_lookup.get(str(pedido_id), 0) == 1 and xs:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=50, zorder=4)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Historial de pedidos con movimiento en el periodo")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.2, borderaxespad=0.0)
    fig.tight_layout()
    note = "La selección se ordena por movimiento acumulado absoluto entre cortes. Los pedidos enviados se marcan con X en su último corte activo observado."
    return fig, note


with get_connection() as conn:
    latest_payload_preview = get_operational_report_payload(conn, current_corte_id=latest_default)
base_df_all = latest_payload_preview["panel_all"]
semana_options = sorted(base_df_all["semana"].dropna().astype(str).unique().tolist(), key=lambda x: int(''.join(filter(str.isdigit, x)) or 999999))
if not semana_options:
    st.warning("No se detectaron semanas válidas en la información cargada. El reporte necesita una semana objetivo.")
    st.stop()

default_semana_index = max(0, len(semana_options) - 1)
default_current_idx = cut_index_by_id.get(latest_default, 0)

st.subheader("1. Alcance del reporte")
a1, a2, a3 = st.columns([1.2, 1.1, 1.0])
with a1:
    selected_semana = st.selectbox("Semana objetivo", options=semana_options, index=default_semana_index)
with a2:
    include_backlog = st.checkbox("Incluir arrastre pendiente de semanas anteriores", value=True)
with a3:
    max_back_label = st.selectbox("Arrastre hacia atrás", options=["Todas", "1 semana", "2 semanas", "4 semanas"], index=0, disabled=not include_backlog)

max_weeks_back = None
if include_backlog:
    max_weeks_back = {"Todas": None, "1 semana": 1, "2 semanas": 2, "4 semanas": 4}.get(max_back_label)

st.subheader("2. Selección de cortes")
c1, c2 = st.columns(2)
with c1:
    current_label = st.selectbox("Corte actual", options=[opt["label"] for opt in cut_options], index=default_current_idx)
current_option = next(opt for opt in cut_options if opt["label"] == current_label)
current_pos = cut_index_by_id[current_option["id"]]
compare_candidates = cut_options[current_pos + 1 :]
default_compare_id = None
with get_connection() as conn:
    default_compare_id = get_previous_active_corte_id(conn, current_option["id"])
compare_labels = [opt["label"] for opt in compare_candidates]
compare_index = 0
if default_compare_id is not None:
    for idx, opt in enumerate(compare_candidates):
        if opt["id"] == default_compare_id:
            compare_index = idx
            break
with c2:
    compare_label = st.selectbox("Comparar contra", options=compare_labels if compare_labels else ["Sin corte anterior disponible"], index=compare_index if compare_labels else 0, disabled=not bool(compare_labels))
compare_option = next((opt for opt in compare_candidates if opt["label"] == compare_label), None)

if not compare_candidates:
    st.warning("Solo hay un corte activo disponible. Necesitas al menos dos cortes activos para medir el efecto de una entrada.")
    st.stop()


def _format_corte_short_label(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        dt = pd.to_datetime(text)
        return dt.strftime("%d-%m %H:%M")
    except Exception:
        return text


def _load_period_history(
    conn,
    monitor_df: pd.DataFrame,
    *,
    compare_corte_id: int | None,
    current_corte_id: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    empty_scores = pd.DataFrame(columns=[
        "pedido_id", "cliente", "group_reporte_display", "es_enviado_periodo",
        "movement_score", "movement_events", "npoints", "unique_pct", "last_pct", "last_label_short",
    ])
    if monitor_df.empty or compare_corte_id is None or current_corte_id is None:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes = pd.read_sql_query(
        """
        SELECT id AS corte_id, fecha_corte, hora_corte, COALESCE(is_active, 1) AS is_active
        FROM pxs_cortes
        """,
        conn,
    )
    if cortes.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    cortes["fecha_hora_corte"] = (cortes["fecha_corte"].fillna("") + " " + cortes["hora_corte"].fillna("")).str.strip()
    cortes["ts"] = pd.to_datetime(cortes["fecha_hora_corte"], errors="coerce")
    cortes = cortes[pd.to_numeric(cortes["is_active"], errors="coerce").fillna(1).astype(int) == 1].copy()

    compare_match = cortes[cortes["corte_id"] == int(compare_corte_id)]
    current_match = cortes[cortes["corte_id"] == int(current_corte_id)]
    if compare_match.empty or current_match.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    compare_ts = compare_match["ts"].iloc[0]
    current_ts = current_match["ts"].iloc[0]
    if pd.isna(compare_ts) or pd.isna(current_ts):
        return pd.DataFrame(), pd.DataFrame(), empty_scores

    start_ts, end_ts = sorted([compare_ts, current_ts])
    cortes_periodo = cortes[(cortes["ts"] >= start_ts) & (cortes["ts"] <= end_ts)].copy()
    cortes_periodo = cortes_periodo.sort_values(["ts", "corte_id"]).reset_index(drop=True)
    if cortes_periodo.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_scores
    cortes_periodo["corte_label_short"] = cortes_periodo["fecha_hora_corte"].map(_format_corte_short_label)

    pedido_ids = monitor_df["pedido_id"].dropna().astype(str).unique().tolist()
    if not pedido_ids:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = get_pedido_history_data(conn, pedido_ids)
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    history_df = history_df[history_df["corte_id"].isin(cortes_periodo["corte_id"])].copy()
    if history_df.empty:
        return pd.DataFrame(), cortes_periodo, empty_scores

    meta_cols = ["pedido_id", "cliente", "group_reporte_display", "group_reporte", "es_enviado_periodo"]
    pedido_meta = monitor_df[meta_cols].drop_duplicates(subset=["pedido_id"]).copy()
    history_df = history_df.merge(
        pedido_meta,
        on="pedido_id",
        how="left",
        suffixes=("", "_scope"),
    )
    if "cliente_scope" in history_df.columns:
        history_df["cliente"] = history_df["cliente_scope"].fillna(history_df["cliente"])
        history_df = history_df.drop(columns=["cliente_scope"])
    history_df = history_df.merge(
        cortes_periodo[["corte_id", "ts", "corte_label_short"]],
        on="corte_id",
        how="left",
    )
    history_df["porcentaje_completado"] = pd.to_numeric(history_df["porcentaje_completado"], errors="coerce").fillna(0)
    history_df["existente_total"] = pd.to_numeric(history_df["existente_total"], errors="coerce").fillna(0)
    history_df["es_enviado_periodo"] = pd.to_numeric(history_df["es_enviado_periodo"], errors="coerce").fillna(0).astype(int)
    history_df = history_df.sort_values(["pedido_id", "ts", "corte_id"]).reset_index(drop=True)

    score_rows = []
    for pedido_id, grp in history_df.groupby("pedido_id", dropna=False):
        grp = grp.sort_values(["ts", "corte_id"]).reset_index(drop=True)
        existente = grp["existente_total"].tolist()
        movement_score = 0.0
        if existente:
            prev = existente[0]
            movement_score += abs(prev)
            for val in existente[1:]:
                movement_score += abs(val - prev)
                prev = val
            if int(grp["es_enviado_periodo"].iloc[0]) == 1:
                movement_score += abs(existente[-1])
        diffs = grp["existente_total"].diff().fillna(grp["existente_total"]).abs()
        movement_events = int((diffs > 0).sum())
        score_rows.append({
            "pedido_id": pedido_id,
            "cliente": grp["cliente"].iloc[0],
            "group_reporte_display": grp["group_reporte_display"].iloc[0],
            "es_enviado_periodo": int(grp["es_enviado_periodo"].iloc[0]),
            "movement_score": round(float(movement_score), 1),
            "movement_events": movement_events,
            "npoints": int(len(grp)),
            "unique_pct": int(pd.Series(grp["porcentaje_completado"]).nunique()),
            "last_pct": round(float(grp["porcentaje_completado"].iloc[-1]), 1),
            "last_label_short": grp["corte_label_short"].iloc[-1],
        })
    scores_df = pd.DataFrame(score_rows)
    if not scores_df.empty:
        scores_df = scores_df.sort_values(["movement_score", "pedido_id"], ascending=[False, True]).reset_index(drop=True)
    return history_df, cortes_periodo, scores_df


def _build_history_top_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    sent_only: bool,
    top_n: int = 5,
) -> tuple[plt.Figure | None, str, pd.DataFrame]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay suficiente información histórica en el periodo para construir esta gráfica.", pd.DataFrame()

    work_scores = scores_df[scores_df["es_enviado_periodo"] == (1 if sent_only else 0)].copy()
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if sent_only:
        work_scores = work_scores[
            (pd.to_numeric(work_scores.get("movement_events"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("unique_pct"), errors="coerce").fillna(0) >= 2)
            & (pd.to_numeric(work_scores.get("npoints"), errors="coerce").fillna(0) >= 2)
        ].copy()
    if work_scores.empty:
        if sent_only:
            return None, "No hay suficientes cortes activos observados para construir una trayectoria legible de pedidos enviados en este periodo.", pd.DataFrame()
        return None, "No hay pedidos que cumplan este criterio dentro del periodo seleccionado.", pd.DataFrame()

    selected = work_scores.head(top_n).copy()
    selected_ids = selected["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    order_map = {pid: idx for idx, pid in enumerate(selected_ids)}
    plot_df["_order"] = plot_df["pedido_id"].map(order_map)
    plot_df = plot_df.sort_values(["_order", "ts", "corte_id"]).reset_index(drop=True)
    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()

    fig, ax = plt.subplots(figsize=(15.2, 7.2))
    end_positions: list[dict[str, float | str]] = []
    max_x = max(len(x_labels) - 1, 0)
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].copy()
        if grp.empty:
            continue
        grp = grp.sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        if not xs:
            continue
        cliente = str(grp["cliente"].iloc[0] if "cliente" in grp.columns else "")
        line, = ax.plot(xs, ys, marker="o", linewidth=2.1, markersize=4.5)
        if sent_only:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=65, zorder=4, color=line.get_color())
        end_positions.append({
            "pedido_id": str(pedido_id),
            "cliente": cliente,
            "x": float(xs[-1]),
            "y": float(ys[-1]),
            "color": line.get_color(),
        })
        max_x = max(max_x, xs[-1])

    if not end_positions:
        return None, "No hay suficientes puntos históricos para los pedidos seleccionados.", pd.DataFrame()

    adjusted_y = _compute_stacked_label_positions([float(item["y"]) for item in end_positions], min_gap=4.0)
    label_x = max_x + 0.55
    for item, y_label in zip(end_positions, adjusted_y):
        ax.plot([item["x"], label_x - 0.05], [item["y"], y_label], linewidth=0.8, alpha=0.6, color=item["color"])
        ax.text(
            label_x,
            y_label,
            _history_series_label(str(item["pedido_id"]), str(item["cliente"]), width=28),
            fontsize=7.4,
            va="center",
            ha="left",
            color=item["color"],
        )

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.2, label_x + 2.3)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Top 5 pedidos enviados con mayor movimiento" if sent_only else "Top 5 pedidos activos con mayor movimiento")
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.77, bottom=0.16, top=0.90)

    if sent_only:
        note = "Se muestran los pedidos enviados del periodo con mayor movimiento acumulado y con historial suficiente para formar una trayectoria legible. La línea termina en su último corte activo observado y el marcador X indica el cierre por envío."
    else:
        note = "Se muestran los pedidos que permanecen activos al cierre del periodo y que tuvieron mayor movimiento acumulado entre los cortes intermedios."
    return fig, note, selected


def _build_history_filtered_chart(
    history_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cortes_df: pd.DataFrame,
    *,
    selected_state: str,
    top_n: int | None,
) -> tuple[plt.Figure | None, str]:
    if history_df.empty or scores_df.empty or cortes_df.empty:
        return None, "No hay información histórica suficiente para este periodo."
    work_scores = scores_df.copy()
    if selected_state == "Solo activos":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 0]
    elif selected_state == "Solo enviados":
        work_scores = work_scores[work_scores["es_enviado_periodo"] == 1]
    work_scores = work_scores[work_scores["movement_score"] > 0].copy()
    if work_scores.empty:
        return None, "No hay pedidos con movimiento para el filtro seleccionado."
    if top_n is not None:
        work_scores = work_scores.head(top_n).copy()
    selected_ids = work_scores["pedido_id"].astype(str).tolist()
    plot_df = history_df[history_df["pedido_id"].astype(str).isin(selected_ids)].copy()
    if plot_df.empty:
        return None, "No hay puntos históricos para el filtro seleccionado."

    x_map = {cid: idx for idx, cid in enumerate(cortes_df["corte_id"].tolist())}
    x_labels = cortes_df["corte_label_short"].tolist()
    fig_height = max(6.2, min(11.5, 4.8 + 0.18 * len(selected_ids)))
    fig, ax = plt.subplots(figsize=(15, fig_height))
    sent_lookup = {str(r["pedido_id"]): int(r["es_enviado_periodo"]) for _, r in work_scores.iterrows()}
    for pedido_id in selected_ids:
        grp = plot_df[plot_df["pedido_id"].astype(str) == pedido_id].sort_values(["ts", "corte_id"])
        xs = grp["corte_id"].map(x_map).tolist()
        ys = pd.to_numeric(grp["porcentaje_completado"], errors="coerce").fillna(0).tolist()
        ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.0, label=str(pedido_id))
        if sent_lookup.get(str(pedido_id), 0) == 1 and xs:
            ax.scatter([xs[-1]], [ys[-1]], marker="X", s=50, zorder=4)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% cumplimiento")
    ax.set_title("Historial de pedidos con movimiento en el periodo")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.2, borderaxespad=0.0)
    fig.tight_layout()
    note = "La selección se ordena por movimiento acumulado absoluto entre cortes. Los pedidos enviados se marcan con X en su último corte activo observado."
    return fig, note


with get_connection() as conn:
    payload = get_operational_report_payload(
        conn,
        semana_objetivo=selected_semana,
        include_backlog=include_backlog,
        max_weeks_back=max_weeks_back,
        current_corte_id=current_option["id"],
        compare_corte_id=compare_option["id"] if compare_option else None,
    )

monitor_df = payload["monitor_df"]
monitor_objetivo = payload["monitor_objetivo"]
monitor_arrastre = payload["monitor_arrastre"]
cobertura_df = payload["cobertura_df"]
cobertura_cliente = payload["cobertura_cliente"]
scope_metrics = payload["scope_metrics"]
group_metrics = payload["group_metrics"]
impact_metrics = payload["impact_metrics"]
breakdown_df = payload["breakdown_df"]
report_text = _normalize_display_text(payload["report_text"])
compare_label_short = payload.get("compare_label") or "Sin corte de comparación"
latest_label = payload.get("latest_label") or "Sin corte actual"
compare_label_pdf = compare_label_short.replace("→", "->")
scope_label = payload.get("scope_label") or selected_semana
scope_note = payload.get("scope_note") or scope_label

monitor_table = _format_monitor_table(monitor_df)
monitor_objetivo_table = _format_monitor_table(monitor_objetivo)
monitor_arrastre_table = _format_monitor_table(monitor_arrastre)
cobertura_table = _format_cobertura_table(cobertura_df)

st.markdown(
    f"**Corte actual:** {latest_label}  \n"
    f"**Comparación usada para medir avance:** {compare_label_short}  \n"
    f"**Alcance del reporte:** {scope_label}"
)
st.caption(scope_note)

st.subheader("3. Resumen ejecutivo")
summary_lines = []
for raw in report_text.splitlines():
    raw = raw.strip()
    if raw.startswith("El universo") or raw.startswith("La semana objetivo") or raw.startswith("Además se están") or raw.startswith("Entre el corte") or raw.startswith("En el periodo"):
        summary_lines.append(raw)
for line in summary_lines:
    st.write(line)

obj_metrics = group_metrics.get(GROUP_OBJECTIVE, {})
back_metrics = group_metrics.get(GROUP_BACKLOG, {})

st.subheader("4. KPIs")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("#### Semana objetivo")
    x1, x2, x3 = st.columns(3)
    x1.metric("Pedidos", obj_metrics.get("pedidos_en_alcance", 0))
    x2.metric("% después", f"{obj_metrics.get('completamiento_ponderado_despues', 0):.1f}%")
    x3.metric("Faltante", f"{obj_metrics.get('faltante_total', 0):.1f}")
    x4, x5 = st.columns(2)
    x4.metric("Con avance", obj_metrics.get("pedidos_con_avance", 0))
    x5.metric("Sin avance", obj_metrics.get("pedidos_sin_avance", 0))
with col_b:
    st.markdown("#### Arrastre pendiente")
    y1, y2, y3 = st.columns(3)
    y1.metric("Pedidos", back_metrics.get("pedidos_en_alcance", 0))
    y2.metric("% después", f"{back_metrics.get('completamiento_ponderado_despues', 0):.1f}%")
    y3.metric("Faltante", f"{back_metrics.get('faltante_total', 0):.1f}")
    y4, y5 = st.columns(2)
    y4.metric("Con avance", back_metrics.get("pedidos_con_avance", 0))
    y5.metric("Sin avance", back_metrics.get("pedidos_sin_avance", 0))
with col_c:
    st.markdown("#### Universo reportado")
    z1, z2, z3 = st.columns(3)
    z1.metric("Pedidos", scope_metrics.get("pedidos_en_alcance", 0))
    z2.metric("Clientes", scope_metrics.get("clientes_en_alcance", 0))
    z3.metric("Avance", f"{scope_metrics.get('avance_pp', 0):+.1f} pp")
    z4, z5, z6, z7 = st.columns(4)
    z4.metric("Piezas movidas", f"{impact_metrics.get('piezas_asignadas_observadas', 0):.1f}")
    z5.metric("Pedidos con avance", impact_metrics.get("pedidos_con_avance", 0))
    z6.metric("Sin avance", impact_metrics.get("pedidos_sin_avance", 0))
    z7.metric("Enviados periodo", impact_metrics.get("pedidos_enviados_periodo", 0))

st.subheader("5. Desglose del alcance")
st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

st.subheader("6. Cobertura observada en el periodo reportado")
st.caption(
    "La cobertura observada se infiere comparando el corte anterior contra el corte actual. Muestra dónde aumentó o disminuyó el existente, sin afirmar una asignación física exacta por entrada."
)
chart_mode = st.radio("Ver impacto por", options=["Cliente", "Pedido"], horizontal=True)
scale_mode = st.selectbox("Escala para la gráfica de impacto", options=["Automática", "Logarítmica", "Zoom manual"], index=0)
manual_upper = None
chart_df = cobertura_cliente.copy()
x_col = "cliente"
title = "Piezas con cambio observado por cliente"
if chart_mode == "Pedido":
    if cobertura_df.empty:
        chart_df = pd.DataFrame(columns=["pedido_id", "incremento_observado"])
    else:
        chart_df = (
            cobertura_df.groupby(["group_reporte", "pedido_id"], dropna=False)
            .agg(
                incremento_observado=("incremento_observado", "sum"),
                es_enviado_periodo=("es_enviado_periodo", "max"),
            )
            .reset_index()
            .sort_values(["incremento_observado", "pedido_id"], ascending=[False, True])
            .reset_index(drop=True)
        )
    x_col = "pedido_id"
    title = "Piezas con cambio observado por pedido"
else:
    if not chart_df.empty:
        chart_df = chart_df.sort_values(["incremento_observado", "cliente"], ascending=[False, True]).reset_index(drop=True)
if scale_mode == "Zoom manual" and not chart_df.empty:
    suggested = float(pd.to_numeric(chart_df["incremento_observado"], errors="coerce").fillna(0).abs().max())
    default_upper = max(10.0, suggested * 0.6)
    manual_upper = st.number_input("Límite superior del eje Y", min_value=1.0, value=float(round(default_upper, 1)), step=1.0)
impact_fig = None
impact_png_bytes = None
impact_chart_caption = "Sin cambio observado para graficar."
impact_fig, clipped = _build_impact_chart(chart_df, x_col=x_col, y_col="incremento_observado", title=title, scale_mode=scale_mode, manual_upper=manual_upper, top_n=None)
impact_png_bytes = _fig_to_png_bytes(impact_fig) if impact_fig is not None else None
impact_chart_caption = title

pdf_impact_df = chart_df.copy()
if not pdf_impact_df.empty:
    pdf_impact_df = pdf_impact_df.sort_values(["incremento_observado", x_col], ascending=[False, True]).reset_index(drop=True)
pdf_impact_fig, _ = _build_impact_chart(pdf_impact_df, x_col=x_col, y_col="incremento_observado", title=title, scale_mode=scale_mode, manual_upper=manual_upper, top_n=None)
pdf_impact_png_bytes = _fig_to_png_bytes(pdf_impact_fig) if pdf_impact_fig is not None else impact_png_bytes
if impact_fig is not None:
    st.pyplot(impact_fig)
    if clipped:
        st.warning("Hay barras por arriba del límite mostrado. La tabla debajo conserva el detalle completo.")
else:
    st.info("No hay cambios observados entre los cortes seleccionados para este alcance.")
st.dataframe(cobertura_table, use_container_width=True, hide_index=True)

st.subheader("7. Cumplimiento actual de pedidos en el alcance")
st.caption("La escala se mantiene fija de 0 a 100% para comparar correctamente el avance entre pedidos. La barra final resalta en otro color los pedidos enviados en el periodo reportado y muestra el delta contra su punto inicial.")
pct_fig = _build_pct_chart(monitor_df, chunk_size=12)
pct_png_bytes = _fig_to_png_bytes(pct_fig) if pct_fig is not None else None
pdf_pct_chart_df = monitor_df.copy()
if not pdf_pct_chart_df.empty:
    pdf_pct_chart_df["_abs_delta"] = pd.to_numeric(pdf_pct_chart_df.get("delta_existente"), errors="coerce").fillna(0).abs()
    pdf_pct_chart_df = pdf_pct_chart_df.sort_values(["_abs_delta", "pedido_id"], ascending=[False, True]).head(18).drop(columns=["_abs_delta"], errors="ignore")
pdf_pct_fig = _build_pct_chart(pdf_pct_chart_df, chunk_size=9)
pdf_pct_png_bytes = _fig_to_png_bytes(pdf_pct_fig) if pdf_pct_fig is not None else pct_png_bytes
if pct_fig is not None:
    st.pyplot(pct_fig)
else:
    st.info("No hay pedidos en el alcance seleccionado para graficar.")


st.subheader("8. Historial de movimientos en el periodo")
with get_connection() as conn:
    history_df, history_cortes_df, history_scores_df = _load_period_history(
        conn,
        monitor_df,
        compare_corte_id=payload.get("previous_corte_id"),
        current_corte_id=payload.get("latest_corte_id"),
    )

history_filtered_fig = None
history_active_fig = None
history_sent_fig = None
history_active_note = ""
history_sent_note = ""
pdf_history_active_png_bytes = None
pdf_history_sent_png_bytes = None

if history_scores_df.empty:
    st.info("No hay suficiente información histórica en el periodo para construir las gráficas de historial.")
else:
    hist_c1, hist_c2, hist_c3 = st.columns([1.2, 1.1, 1.0])
    with hist_c1:
        history_state = st.selectbox("Universo histórico", options=["Todos con movimiento", "Solo activos", "Solo enviados"], index=0)
    with hist_c2:
        history_limit_label = st.selectbox("Cantidad de pedidos a mostrar", options=["Top 10", "Top 15", "Top 20", "Todos"], index=1)
    with hist_c3:
        st.metric("Pedidos con movimiento", int(len(history_scores_df[history_scores_df["movement_score"] > 0])))

    history_limit = None if history_limit_label == "Todos" else int(history_limit_label.split()[-1])
    history_filtered_fig, history_filtered_note = _build_history_filtered_chart(
        history_df,
        history_scores_df,
        history_cortes_df,
        selected_state=history_state,
        top_n=history_limit,
    )
    if history_filtered_fig is not None:
        st.pyplot(history_filtered_fig)
        st.caption(history_filtered_note)
    else:
        st.info(history_filtered_note)

    history_active_fig, history_active_note, _ = _build_history_top_chart(
        history_df, history_scores_df, history_cortes_df, sent_only=False, top_n=5
    )
    history_sent_fig, history_sent_note, _ = _build_history_top_chart(
        history_df, history_scores_df, history_cortes_df, sent_only=True, top_n=5
    )
    pdf_history_active_png_bytes = _fig_to_png_bytes(history_active_fig) if history_active_fig is not None else None
    pdf_history_sent_png_bytes = _fig_to_png_bytes(history_sent_fig) if history_sent_fig is not None else None

st.subheader("9. Tabla de monitoreo del compromiso")
view_tab1, view_tab2, view_tab3 = st.tabs(["Universo completo", "Solo semana objetivo", "Solo arrastre pendiente"])
with view_tab1:
    st.dataframe(monitor_table, use_container_width=True, hide_index=True)
with view_tab2:
    st.dataframe(monitor_objetivo_table, use_container_width=True, hide_index=True)
with view_tab3:
    if monitor_arrastre_table.empty:
        st.info("No hay arrastre pendiente dentro del alcance actual.")
    else:
        st.dataframe(monitor_arrastre_table, use_container_width=True, hide_index=True)

st.subheader("10. Descargar reporte")
st.caption("La descarga principal es un PDF ejecutivo. Los CSV quedan solo como apoyo interno.")
pdf_final_section = st.radio(
    "Sección final del PDF",
    options=["Gráficas de historial", "Tablas operativas"],
    horizontal=True,
    help="Las dos primeras gráficas del reporte siempre se incluyen. Aquí decides si la parte final del PDF muestra las dos gráficas de historial o las tablas operativas amplias.",
)
history_section_mode = "tables" if pdf_final_section == "Tablas operativas" else "charts"
if PDF_AVAILABLE:
    pdf_bytes = build_operational_report_pdf(
        scope_label=scope_label,
        latest_label=latest_label,
        compare_label=compare_label_pdf,
        report_text=report_text.replace("→", "->"),
        scope_metrics=scope_metrics,
        impact_metrics=impact_metrics,
        objective_metrics=obj_metrics,
        backlog_metrics=back_metrics,
        breakdown_table=breakdown_df,
        monitor_table=monitor_table,
        cobertura_table=cobertura_table,
        pct_chart_png=pdf_pct_png_bytes,
        impact_chart_png=pdf_impact_png_bytes,
        impact_chart_caption=impact_chart_caption,
        history_active_chart_png=pdf_history_active_png_bytes,
        history_sent_chart_png=pdf_history_sent_png_bytes,
        history_active_note=history_active_note,
        history_sent_note=history_sent_note,
        history_section_mode=history_section_mode,
    )
    st.download_button(
        "Descargar reporte PDF",
        data=pdf_bytes,
        file_name="reporte_operativo_entrada.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
else:
    st.warning(
        "La descarga en PDF no está disponible en este entorno porque falta la dependencia 'reportlab'. "
        f"Detalle: {PDF_IMPORT_ERROR}"
    )

with st.expander("Descargas de apoyo"):
    st.download_button(
        "Descargar reporte en texto (.md)",
        data=report_text.encode("utf-8"),
        file_name="reporte_operativo_entrada.md",
        mime="text/markdown",
    )
    monitor_csv = monitor_table.to_csv(index=False).encode("utf-8-sig")
    cobertura_csv = cobertura_table.to_csv(index=False).encode("utf-8-sig")
    x1, x2 = st.columns(2)
    with x1:
        st.download_button("Tabla de monitoreo (.csv)", data=monitor_csv, file_name="reporte_monitoreo_compromisos.csv", mime="text/csv")
    with x2:
        st.download_button("Cobertura observada del periodo (.csv)", data=cobertura_csv, file_name="reporte_cobertura_periodo_reportado.csv", mime="text/csv")

for fig in [pct_fig, impact_fig, pdf_pct_fig, pdf_impact_fig, history_filtered_fig, history_active_fig, history_sent_fig]:
    if fig is not None:
        plt.close(fig)
