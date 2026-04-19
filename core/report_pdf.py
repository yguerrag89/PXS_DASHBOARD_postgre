from __future__ import annotations

from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.doctemplate import LayoutError

PAGE_SIZE = landscape(A4)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=21,
            textColor=colors.HexColor("#17324D"),
            alignment=TA_LEFT,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=10.5,
            textColor=colors.HexColor("#4A5A6A"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeader",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=13.5,
            textColor=colors.HexColor("#17324D"),
            spaceBefore=5,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallLabel",
            parent=styles["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9,
            textColor=colors.HexColor("#34506B"),
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallValue",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=9.2,
            textColor=colors.HexColor("#142130"),
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCompact",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=10.5,
            textColor=colors.HexColor("#1F2933"),
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCell",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=6.9,
            leading=8.2,
            textColor=colors.black,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCellCenter",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=6.8,
            leading=8.0,
            textColor=colors.black,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Note",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=7.8,
            leading=9.2,
            textColor=colors.HexColor("#5B6570"),
            spaceAfter=3,
        )
    )
    return styles


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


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


def _meta_table(meta_rows: list[tuple[str, str]], styles) -> Table:
    rows = [
        [Paragraph(_clean_text(k), styles["SmallLabel"]), Paragraph(_clean_text(v), styles["SmallValue"])]
        for k, v in meta_rows
    ]
    tbl = Table(rows, colWidths=[40 * mm, 215 * mm], hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F7FA")),
                ("BOX", (0, 0), (-1, -1), 0.55, colors.HexColor("#C8D4DF")),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E2EC")),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _metric_card_table(title: str, metrics: list[tuple[str, str]], styles) -> Table:
    pairs = list(metrics)
    if len(pairs) % 2 != 0:
        pairs.append(("", ""))

    rows = [[Paragraph(_clean_text(title), styles["SmallLabel"]), "", "", ""]]
    for idx in range(0, len(pairs), 2):
        left = pairs[idx]
        right = pairs[idx + 1]
        rows.append(
            [
                Paragraph(_clean_text(left[0]), styles["SmallLabel"]),
                Paragraph(_clean_text(left[1]), styles["SmallValue"]),
                Paragraph(_clean_text(right[0]), styles["SmallLabel"]),
                Paragraph(_clean_text(right[1]), styles["SmallValue"]),
            ]
        )

    tbl = Table(rows, colWidths=[19 * mm, 12 * mm, 19 * mm, 12 * mm], hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (-1, 0)),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1F7")),
                ("BOX", (0, 0), (-1, -1), 0.55, colors.HexColor("#C8D4DF")),
                ("INNERGRID", (0, 1), (-1, -1), 0.3, colors.HexColor("#E3EAF1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.2),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _kpi_blocks(scope_metrics: dict, impact_metrics: dict, objective_metrics: dict, backlog_metrics: dict, styles) -> Table:
    left = _metric_card_table(
        "Semana objetivo",
        [
            ("Pedidos", str(objective_metrics.get("pedidos_en_alcance", 0))),
            ("% después", f"{objective_metrics.get('completamiento_ponderado_despues', 0):.1f}%"),
            ("Faltante", f"{objective_metrics.get('faltante_total', 0):.1f}"),
            ("Con avance", str(objective_metrics.get("pedidos_con_avance", 0))),
            ("Sin avance", str(objective_metrics.get("pedidos_sin_avance", 0))),
        ],
        styles,
    )
    mid = _metric_card_table(
        "Arrastre pendiente",
        [
            ("Pedidos", str(backlog_metrics.get("pedidos_en_alcance", 0))),
            ("% después", f"{backlog_metrics.get('completamiento_ponderado_despues', 0):.1f}%"),
            ("Faltante", f"{backlog_metrics.get('faltante_total', 0):.1f}"),
            ("Con avance", str(backlog_metrics.get("pedidos_con_avance", 0))),
            ("Sin avance", str(backlog_metrics.get("pedidos_sin_avance", 0))),
        ],
        styles,
    )
    bottom = _metric_card_table(
        "Universo reportado",
        [
            ("Pedidos", str(scope_metrics.get("pedidos_en_alcance", 0))),
            ("Clientes", str(scope_metrics.get("clientes_en_alcance", 0))),
            ("Avance", f"{scope_metrics.get('avance_pp', 0):+.1f} pp"),
            ("Piezas movidas", f"{impact_metrics.get('piezas_asignadas_observadas', 0):.1f}"),
            ("Pedidos con avance", str(impact_metrics.get("pedidos_con_avance", 0))),
            ("Sin avance", str(impact_metrics.get("pedidos_sin_avance", 0))),
            ("Enviados periodo", str(impact_metrics.get("pedidos_enviados_periodo", 0))),
        ],
        styles,
    )

    wrapper = Table(
        [
            [left, mid],
            [bottom, ""],
        ],
        colWidths=[126 * mm, 126 * mm],
        hAlign="LEFT",
    )
    wrapper.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("SPAN", (0, 1), (1, 1)),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return wrapper


def _df_to_reportlab_table(df: pd.DataFrame, col_widths: list[float], styles, empty_message: str) -> Table:
    if df.empty:
        tbl = Table(
            [[Paragraph(_clean_text(empty_message), styles["BodyCompact"])]],
            colWidths=[sum(col_widths)],
            hAlign="LEFT",
        )
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFBFC")),
                    ("BOX", (0, 0), (-1, -1), 0.45, colors.HexColor("#D9E2EC")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        return tbl

    headers = [Paragraph(_clean_text(col), styles["SmallLabel"]) for col in df.columns]
    rows = [headers]
    centerish = {
        "Semana",
        "Fecha producción",
        "Fecha logística",
        "Cantidad pedida",
        "Existente antes",
        "Existente después",
        "Cambio existente",
        "% antes",
        "% después",
        "Faltante actual",
        "Estado",
        "Existente línea antes",
        "Existente línea después",
        "Cambio observado",
        "Cambio observado",
        "Cantidad línea actual",
        "% línea después",
        "% del pedido cubierto por este cambio",
        "Pedidos",
        "Completos",
        "Con avance",
        "Sin avance",
    }
    for _, row in df.iterrows():
        rendered = []
        for col in df.columns:
            style = styles["TableCellCenter"] if col in centerish else styles["TableCell"]
            rendered.append(Paragraph(_clean_text(row[col]), style))
        rows.append(rendered)

    tbl = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1F7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C8D6")),
                ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D9E2EC")),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFBFC")]),
            ]
        )
    )
    return tbl


def _png_to_image(png_bytes: bytes, width_mm: float, max_height_mm: float) -> Image:
    img = Image(BytesIO(png_bytes))
    natural_width = float(getattr(img, "imageWidth", 0) or 0)
    natural_height = float(getattr(img, "imageHeight", 0) or 0)
    if natural_width <= 0 or natural_height <= 0:
        return img

    target_width_pt = width_mm * mm
    max_height_pt = max_height_mm * mm
    width_scale = target_width_pt / natural_width
    height_scale = max_height_pt / natural_height
    scale = min(width_scale, height_scale, 1.0)

    img.drawWidth = natural_width * scale
    img.drawHeight = natural_height * scale
    return img


def _extract_summary_lines(report_text: str) -> list[str]:
    lines: list[str] = []
    capture = False
    for raw in (report_text or "").splitlines():
        line = raw.strip()
        if line.startswith("## Resumen ejecutivo"):
            capture = True
            continue
        if capture and line.startswith("## "):
            break
        if capture and line:
            lines.append(line.lstrip("- "))
    return lines


def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(doc.leftMargin, 10 * mm, "Reporte operativo posterior a entrada")
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 10 * mm, f"Página {doc.page}")
    canvas.restoreState()


def _build_story(
    *,
    styles,
    scope_label: str,
    latest_label: str,
    compare_label: str,
    report_text: str,
    scope_metrics: dict,
    impact_metrics: dict,
    objective_metrics: dict,
    backlog_metrics: dict,
    breakdown_table: pd.DataFrame,
    monitor_table: pd.DataFrame,
    cobertura_table: pd.DataFrame,
    pct_chart_png: bytes | None,
    impact_chart_png: bytes | None,
    impact_chart_caption: str,
    history_active_chart_png: bytes | None,
    history_sent_chart_png: bytes | None,
    history_active_note: str,
    history_sent_note: str,
    coverage_img_max_height_mm: float,
    pct_img_max_height_mm: float,
    history_img_max_height_mm: float,
    include_images: bool,
    history_section_mode: str = "charts",
):
    story = []
    story.append(Paragraph("Reporte operativo posterior a entrada", styles["ReportTitle"]))
    story.append(
        Paragraph(
            "Seguimiento del compromiso semanal, cobertura observada en el periodo reportado y monitoreo del alcance después de cada entrada.",
            styles["ReportSubtitle"],
        )
    )
    story.append(
        _meta_table(
            [
                ("Corte actual", latest_label or "Sin corte actual"),
                ("Comparación usada", compare_label or "Sin corte de comparación"),
                ("Alcance del reporte", scope_label or "Todas las semanas"),
            ],
            styles,
        )
    )
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("Resumen ejecutivo", styles["SectionHeader"]))
    for line in _extract_summary_lines(_normalize_display_text(report_text)):
        story.append(Paragraph(_clean_text(line), styles["BodyCompact"]))
    story.append(Spacer(1, 1.5 * mm))

    story.append(Paragraph("KPIs principales", styles["SectionHeader"]))
    story.append(_kpi_blocks(scope_metrics, impact_metrics, objective_metrics, backlog_metrics, styles))
    story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("Desglose del alcance", styles["SectionHeader"]))
    story.append(
        _df_to_reportlab_table(
            breakdown_table,
            [44 * mm, 20 * mm, 24 * mm, 24 * mm, 20 * mm, 22 * mm, 22 * mm],
            styles,
            "No hay grupos para mostrar en el desglose del alcance.",
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Cobertura observada en el periodo reportado", styles["SectionHeader"]))
    story.append(
        Paragraph(
            "La cobertura observada se infiere comparando el corte anterior contra el corte actual. Muestra dónde aumentó o disminuyó el existente, sin afirmar una asignación física exacta por entrada. Para el desglose completo de movimientos consulta la app.",
            styles["Note"],
        )
    )
    story.append(Paragraph(_clean_text(_normalize_display_text(impact_chart_caption)), styles["BodyCompact"]))
    if include_images and impact_chart_png:
        story.append(_png_to_image(impact_chart_png, width_mm=266, max_height_mm=coverage_img_max_height_mm))
    else:
        story.append(Paragraph("Sin gráfica disponible para este alcance.", styles["BodyCompact"]))

    story.append(PageBreak())
    story.append(Paragraph("Cumplimiento actual de pedidos en el alcance", styles["SectionHeader"]))
    story.append(
        Paragraph(
            "Escala fija de 0 a 100% para comparar correctamente el avance entre pedidos. La barra final resalta los pedidos enviados en el periodo y muestra el delta contra su punto inicial. Para el detalle pedido por pedido consulta la app.",
            styles["Note"],
        )
    )
    if include_images and pct_chart_png:
        story.append(_png_to_image(pct_chart_png, width_mm=266, max_height_mm=pct_img_max_height_mm))
    else:
        story.append(Paragraph("Sin gráfica disponible para este alcance.", styles["BodyCompact"]))

    if history_section_mode == "tables":
        story.append(PageBreak())
        story.append(Paragraph("Tabla de Cobertura observada en el periodo reportado", styles["SectionHeader"]))
        story.append(Paragraph("Desglose operativo de los movimientos observados en el periodo reportado. Esta tabla amplía la cobertura mostrada en la gráfica superior.", styles["Note"]))
        story.append(
            _df_to_reportlab_table(
                cobertura_table,
                [22 * mm, 22 * mm, 18 * mm, 32 * mm, 68 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 16 * mm, 16 * mm],
                styles,
                "No hay movimientos observados para mostrar en la tabla de cobertura.",
            )
        )

        story.append(PageBreak())
        story.append(Paragraph("Tabla de monitoreo del compromiso", styles["SectionHeader"]))
        story.append(Paragraph("Detalle operativo del estado actual de los pedidos del alcance, incluyendo el antes, después y cambio observado entre el corte de comparación y el corte actual.", styles["Note"]))
        story.append(
            _df_to_reportlab_table(
                monitor_table,
                [20 * mm, 22 * mm, 30 * mm, 16 * mm, 16 * mm, 16 * mm, 16 * mm, 14 * mm, 14 * mm, 14 * mm, 10 * mm, 10 * mm, 14 * mm, 14 * mm, 30 * mm],
                styles,
                "No hay pedidos para mostrar en la tabla de monitoreo del compromiso.",
            )
        )
    else:
        story.append(PageBreak())
        story.append(Paragraph("Top 5 pedidos activos con mayor movimiento", styles["SectionHeader"]))
        story.append(Paragraph(_clean_text(history_active_note or "Se muestran los pedidos activos con mayor movimiento observado entre los cortes intermedios del periodo. Para ver todos los pedidos y aplicar filtros consulta la app."), styles["Note"]))
        if include_images and history_active_chart_png:
            story.append(_png_to_image(history_active_chart_png, width_mm=266, max_height_mm=history_img_max_height_mm))
        else:
            story.append(Paragraph("Sin gráfica disponible para este alcance.", styles["BodyCompact"]))

        story.append(PageBreak())
        story.append(Paragraph("Top 5 pedidos enviados con mayor movimiento", styles["SectionHeader"]))
        story.append(Paragraph(_clean_text(history_sent_note or "Se muestran los pedidos enviados del periodo con mayor movimiento acumulado. La línea termina en su último corte activo observado y el cierre por envío queda señalado en la propia gráfica. Para el detalle completo consulta la app."), styles["Note"]))
        if include_images and history_sent_chart_png:
            story.append(_png_to_image(history_sent_chart_png, width_mm=266, max_height_mm=history_img_max_height_mm))
        else:
            story.append(Paragraph("Sin gráfica disponible para este alcance.", styles["BodyCompact"]))
    return story


def _build_pdf_bytes(doc: SimpleDocTemplate, story) -> bytes:
    buffer = doc.filename
    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    buffer.seek(0)
    return buffer.getvalue()


def build_operational_report_pdf(
    *,
    scope_label: str,
    latest_label: str,
    compare_label: str,
    report_text: str,
    scope_metrics: dict,
    impact_metrics: dict,
    objective_metrics: dict,
    backlog_metrics: dict,
    breakdown_table: pd.DataFrame,
    monitor_table: pd.DataFrame,
    cobertura_table: pd.DataFrame,
    pct_chart_png: bytes | None,
    impact_chart_png: bytes | None,
    impact_chart_caption: str,
    history_active_chart_png: bytes | None,
    history_sent_chart_png: bytes | None,
    history_active_note: str = "",
    history_sent_note: str = "",
    history_section_mode: str = "charts",
) -> bytes:
    styles = _styles()

    attempts = [
        dict(coverage_img_max_height_mm=145.0, pct_img_max_height_mm=145.0, history_img_max_height_mm=145.0, include_images=True),
        dict(coverage_img_max_height_mm=132.0, pct_img_max_height_mm=136.0, history_img_max_height_mm=136.0, include_images=True),
        dict(coverage_img_max_height_mm=0.0, pct_img_max_height_mm=0.0, history_img_max_height_mm=0.0, include_images=False),
    ]

    last_error: Exception | None = None
    for attempt in attempts:
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=PAGE_SIZE,
            leftMargin=14 * mm,
            rightMargin=14 * mm,
            topMargin=14 * mm,
            bottomMargin=16 * mm,
            title="Reporte operativo posterior a entrada",
            author="ChatGPT",
        )
        story = _build_story(
            styles=styles,
            scope_label=scope_label,
            latest_label=latest_label,
            compare_label=compare_label,
            report_text=report_text,
            scope_metrics=scope_metrics,
            impact_metrics=impact_metrics,
            objective_metrics=objective_metrics,
            backlog_metrics=backlog_metrics,
            breakdown_table=breakdown_table,
            monitor_table=monitor_table,
            cobertura_table=cobertura_table,
            pct_chart_png=pct_chart_png,
            impact_chart_png=impact_chart_png,
            impact_chart_caption=impact_chart_caption,
            history_active_chart_png=history_active_chart_png,
            history_sent_chart_png=history_sent_chart_png,
            history_active_note=history_active_note,
            history_sent_note=history_sent_note,
            coverage_img_max_height_mm=attempt["coverage_img_max_height_mm"],
            pct_img_max_height_mm=attempt["pct_img_max_height_mm"],
            history_img_max_height_mm=attempt["history_img_max_height_mm"],
            include_images=attempt["include_images"],
            history_section_mode=history_section_mode,
        )
        try:
            doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
            buffer.seek(0)
            return buffer.getvalue()
        except LayoutError as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    raise RuntimeError("No fue posible construir el PDF del reporte operativo.")
