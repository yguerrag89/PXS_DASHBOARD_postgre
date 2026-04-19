from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from core.db import backend_label, get_connection, init_db, row_get


st.set_page_config(
    page_title="WMS Reportes App",
    page_icon="📦",
    layout="wide",
)


def _safe_count(conn, table_name: str) -> int:
    try:
        row = conn.execute(f"SELECT COUNT(*) AS total FROM {table_name}").fetchone()
        return int(row_get(row, "total", 0, 0))
    except Exception:
        return 0


def _read_last_corte(conn) -> dict[str, str | int] | None:
    row = conn.execute(
        """
        SELECT id, fecha_corte, hora_corte, nombre_archivo,
               pedidos_activos_detectados, lineas_activas_detectadas, pedidos_enviados_detectados
        FROM pxs_cortes
        ORDER BY fecha_corte DESC, hora_corte DESC, id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row_get(row, "id", 0)),
        "fecha_corte": row_get(row, "fecha_corte", 1),
        "hora_corte": row_get(row, "hora_corte", 2),
        "nombre_archivo": row_get(row, "nombre_archivo", 3),
        "pedidos_activos_detectados": int(row_get(row, "pedidos_activos_detectados", 4, 0)),
        "lineas_activas_detectadas": int(row_get(row, "lineas_activas_detectadas", 5, 0)),
        "pedidos_enviados_detectados": int(row_get(row, "pedidos_enviados_detectados", 6, 0)),
    }


def _read_last_programa(conn) -> dict[str, str | int] | None:
    row = conn.execute(
        """
        SELECT id, nombre_archivo, fecha_carga
        FROM programa_versiones
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row_get(row, "id", 0)),
        "nombre_archivo": row_get(row, "nombre_archivo", 1),
        "fecha_carga": row_get(row, "fecha_carga", 2),
    }


def _build_page_guide() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Página": "Carga", "Para qué sirve": "Subir programa semanal y cortes PXS.", "Cuándo usarla": "Cada vez que entre un archivo nuevo."},
            {"Página": "Panel principal", "Para qué sirve": "Revisar pedidos visibles, retrasos, riesgo y avance.", "Cuándo usarla": "Consulta diaria o antes de una reunión."},
            {"Página": "Detalle e historial", "Para qué sirve": "Seguir un pedido puntual y ver cómo cambió entre cortes.", "Cuándo usarla": "Cuando quieras investigar un caso específico."},
            {"Página": "Reporte operativo", "Para qué sirve": "Generar texto e imagen resumidos para compartir.", "Cuándo usarla": "Cuando necesites mandar corte al grupo."},
            {"Página": "Dashboard enviados", "Para qué sirve": "Medir KPIs del universo ya enviado y revisar tendencias por fecha de entrega.", "Cuándo usarla": "Cuando quieras analizar desempeño de pedidos ya cerrados."},
        ]
    )


init_db()

st.title("📦 WMS Reportes App")
st.caption("Aplicación de consulta para cargar cortes, revisar pedidos y compartir reportes operativos.")

with get_connection() as conn:
    total_programas = _safe_count(conn, "programa_versiones")
    total_cortes = _safe_count(conn, "pxs_cortes")
    total_lineas_activas = _safe_count(conn, "pxs_activos_lineas")
    total_lineas_enviadas = _safe_count(conn, "pxs_enviados_lineas")
    last_programa = _read_last_programa(conn)
    last_corte = _read_last_corte(conn)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Programas cargados", total_programas)
col2.metric("Cortes PXS cargados", total_cortes)
col3.metric("Líneas activas guardadas", total_lineas_activas)
col4.metric("Líneas enviadas guardadas", total_lineas_enviadas)

status_left, status_right = st.columns([1.05, 0.95])

with status_left:
    st.subheader("Ruta recomendada")
    st.markdown(
        """
1. Entra a **Carga** y sube primero el programa semanal.
2. En la misma página sube el **corte PXS** que quieres consultar.
3. Ve a **Panel principal** para revisar el estado general con filtros.
4. Usa **Detalle e historial** para analizar uno o varios pedidos.
5. Abre **Reporte operativo** cuando necesites compartir un resumen.
6. Entra a **Dashboard enviados** para revisar KPI y comportamiento de los pedidos ya enviados.
        """.strip()
    )

    st.subheader("Qué significa cada fuente")
    st.markdown(
        """
- **Programa semanal**: lo planeado para producción y logística.
- **Hoja 1 del PXS**: la foto operativa del corte que estás cargando.
- **Hoja 2026 del PXS**: apoyo para validar enviados e histórico.
- **Panel y reportes**: vista resumida por pedido para consulta.
        """.strip()
    )

with status_right:
    st.subheader("Estado actual de la información")
    if last_programa is None and last_corte is None:
        st.info("Todavía no hay información cargada. El primer paso es entrar a la página 'Carga'.")
    else:
        if last_programa is None:
            st.warning("No hay programa semanal cargado todavía.")
        else:
            st.write(f"**Último programa:** {last_programa['nombre_archivo']}")
            st.write(f"**Fecha de carga:** {last_programa['fecha_carga']}")

        st.divider()
        if last_corte is None:
            st.warning("No hay cortes PXS cargados todavía.")
        else:
            st.write(f"**Último corte:** {last_corte['nombre_archivo']}")
            st.write(f"**Momento del corte:** {last_corte['fecha_corte']} {last_corte['hora_corte']}")
            stat1, stat2, stat3 = st.columns(3)
            stat1.metric("Pedidos activos", last_corte['pedidos_activos_detectados'])
            stat2.metric("Líneas activas", last_corte['lineas_activas_detectadas'])
            stat3.metric("Pedidos enviados", last_corte['pedidos_enviados_detectados'])

st.divider()
left, right = st.columns([1.05, 0.95])
with left:
    st.subheader("Mapa rápido de páginas")
    st.dataframe(_build_page_guide(), use_container_width=True, hide_index=True)

with right:
    st.subheader("Antes de empezar")
    st.markdown(
        """
- Si no ves información, revisa primero que ya exista un **programa** y al menos un **corte PXS**.
- Si un pedido no aparece donde esperas, usa **Detalle e historial** para buscarlo por cliente, pedido o semana.
- Si necesitas compartir un resumen rápido, ve directo a **Reporte operativo**.
- Si necesitas revisar desempeño de pedidos ya cerrados, usa **Dashboard enviados**.
        """.strip()
    )

with st.expander("Configuración de base de datos", expanded=False):
    st.code(backend_label())
    st.caption("Para Streamlit Cloud usa PostgreSQL remoto y guarda la URL en los Secrets. No subas app.db a GitHub.")

st.success("La base ya está lista. Continúa por la página 'Carga' desde la barra lateral.")
