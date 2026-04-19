from __future__ import annotations

from datetime import date, datetime, time

import pandas as pd
import streamlit as st

from core.db import (
    db_session,
    get_connection,
    get_latest_program_version_id,
    init_db,
    list_program_versions,
    list_pxs_cortes,
    set_program_version_active,
    set_pxs_corte_active,
)
from core.loaders.programa_loader import (
    compute_file_hash as compute_program_hash,
    normalize_programa,
    read_programa_excel,
    save_programa,
    validate_programa,
)
from core.loaders.pxs_loader import (
    compute_file_hash as compute_pxs_hash,
    normalize_pxs_hoja1,
    normalize_pxs_hoja2026,
    read_pxs_excel,
    save_pxs_cut,
    validate_pxs,
)


st.set_page_config(page_title="Carga", page_icon="📥", layout="wide")
init_db()

st.title("📥 Carga de información")
st.caption("Sube el programa semanal y el archivo PXS del corte. Esta pantalla valida y guarda información para consulta.")


def _program_preview(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "pedido_id",
        "cliente",
        "semana",
        "fecha_produccion",
        "fecha_logistica",
        "observacion_inconveniente",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].head(15).copy()


def _pedido_key(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    if "-" in text:
        serie, folio = text.split("-", 1)
    else:
        import re
        match = re.match(r"^([A-Z]{2,4}\d?)(\d+)$", text)
        if not match:
            return text
        serie, folio = match.group(1), match.group(2)
    import re
    digits = re.sub(r"\D", "", folio)
    if not digits:
        return serie
    return f"{serie}|{int(digits)}"


def _build_cross_check(conn, hoja1: pd.DataFrame) -> dict[str, int]:
    activos = int(hoja1["pedido_id"].nunique()) if not hoja1.empty and "pedido_id" in hoja1.columns else 0
    if activos == 0:
        return {"activos": 0, "con_programa": 0, "sin_programa": 0}

    version_id = get_latest_program_version_id(conn)
    if version_id is None:
        return {"activos": activos, "con_programa": 0, "sin_programa": activos}

    programa_df = pd.read_sql_query(
        """
        SELECT pedido_id
        FROM programa_pedidos
        WHERE version_id = ?
        """,
        conn,
        params=(version_id,),
    )
    programa_keys = {key for key in programa_df["pedido_id"].map(_pedido_key).tolist() if key}
    activos_keys = {key for key in hoja1["pedido_id"].map(_pedido_key).tolist() if key}
    con_programa = len(activos_keys & programa_keys)
    return {
        "activos": activos,
        "con_programa": int(con_programa),
        "sin_programa": int(max(0, activos - con_programa)),
    }


def _pxs_preview(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["pedido_id", "cliente", "producto", "cantidad", "existente", "faltante"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].head(15).copy()


def _read_recent_program_loads(conn, limit: int = 10) -> pd.DataFrame:
    rows = list_program_versions(conn, include_inactive=True, limit=limit)
    return pd.DataFrame([dict(row) for row in rows]) if rows else pd.DataFrame()


def _read_recent_pxs_loads(conn, limit: int = 10) -> pd.DataFrame:
    rows = list_pxs_cortes(conn, include_inactive=True, limit=limit)
    return pd.DataFrame([dict(row) for row in rows]) if rows else pd.DataFrame()


def _format_recent_program_loads(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Versión", "Archivo", "Fecha de carga", "Estado", "Motivo", "Notas"])
    out = df.copy()
    out["Versión"] = out["id"]
    out["Archivo"] = out["nombre_archivo"]
    out["Fecha de carga"] = out["fecha_carga"]
    out["Estado"] = out["is_active"].map({1: "Activa", 0: "Anulada"}).fillna("Activa")
    out["Motivo"] = out["inactive_reason"].fillna("")
    out["Notas"] = out["notas"]
    return out[["Versión", "Archivo", "Fecha de carga", "Estado", "Motivo", "Notas"]]


def _format_recent_pxs_loads(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Corte", "Archivo", "Momento", "Pedidos activos", "Pedidos enviados", "Estado", "Motivo", "Notas"])
    out = df.copy()
    out["Corte"] = out["id"]
    out["Archivo"] = out["nombre_archivo"]
    out["Momento"] = out["fecha_corte"].fillna("").astype(str) + " " + out["hora_corte"].fillna("").astype(str)
    out["Momento"] = out["Momento"].str.strip()
    out["Pedidos activos"] = out["pedidos_activos_detectados"]
    out["Pedidos enviados"] = out["pedidos_enviados_detectados"]
    out["Estado"] = out["is_active"].map({1: "Activa", 0: "Anulada"}).fillna("Activa")
    out["Motivo"] = out["inactive_reason"].fillna("")
    out["Notas"] = out["notas"]
    return out[["Corte", "Archivo", "Momento", "Pedidos activos", "Pedidos enviados", "Estado", "Motivo", "Notas"]]


program_tab, pxs_tab = st.tabs(["Programa semanal", "Corte PXS"])

with program_tab:
    st.subheader("Programa semanal")
    st.info("Usa esta carga para guardar lo planeado: pedido, cliente, semana y fechas de producción o logística.")
    program_file = st.file_uploader(
        "Selecciona el archivo del programa",
        type=["xlsx", "xlsm", "xls"],
        key="program_file",
    )

    if program_file is not None:
        program_bytes = program_file.getvalue()
        try:
            raw_df = read_programa_excel(program_bytes)
            normalized_df = normalize_programa(raw_df)
            validation = validate_programa(normalized_df)
            file_hash = compute_program_hash(program_bytes)

            if validation.ok:
                st.success(validation.message)
            else:
                st.error(validation.message)

            c1, c2, c3 = st.columns(3)
            c1.metric("Filas detectadas", validation.rows_detected)
            c2.metric("Filas válidas", validation.rows_valid)
            c3.metric("Filas inválidas", validation.rows_invalid)

            if validation.warnings:
                for warning in validation.warnings:
                    st.warning(warning)

            st.markdown("**Vista previa del programa**")
            st.dataframe(_program_preview(normalized_df), use_container_width=True, hide_index=True)

            notas_programa = st.text_input("Notas de carga del programa", key="notas_programa")
            save_program = st.button("Guardar programa", type="primary", key="save_program")

            if save_program:
                if not validation.ok:
                    st.error("No se puede guardar porque el programa no pasó la validación.")
                else:
                    try:
                        with db_session() as conn:
                            version_id = save_programa(
                                conn,
                                normalized_df,
                                nombre_archivo=program_file.name,
                                hash_archivo=file_hash,
                                notas=notas_programa or None,
                            )
                        st.success(f"Programa guardado correctamente: {program_file.name}")
                        st.caption(f"Versión guardada: {version_id}")
                    except Exception as exc:
                        st.error(f"No fue posible guardar el programa: {exc}")

        except Exception as exc:
            st.error(f"No fue posible leer el programa: {exc}")

with pxs_tab:
    st.subheader("Corte PXS")
    st.info("Usa esta carga para guardar la foto operativa del corte. Hoja 1 alimenta la vista principal y Hoja 2026 apoya el histórico de enviados.")
    pxs_file = st.file_uploader(
        "Selecciona el archivo PXS",
        type=["xlsx", "xlsm", "xls"],
        key="pxs_file",
    )

    col_fecha, col_slot, col_hora = st.columns([1, 1, 1])
    fecha_corte = col_fecha.date_input("Fecha del corte", value=date.today(), key="fecha_corte")
    slot_map = {"09:30": time(9, 30), "12:30": time(12, 30), "15:00": time(15, 0), "Personalizada": None}
    slot_choice = col_slot.selectbox("Corte operativo", options=list(slot_map.keys()), index=0, key="slot_corte")
    default_time = slot_map.get(slot_choice) or datetime.now().time().replace(second=0, microsecond=0)
    hora_corte = col_hora.time_input("Hora del corte", value=default_time, key="hora_corte", disabled=slot_choice != "Personalizada")
    if slot_choice != "Personalizada":
        hora_corte = slot_map[slot_choice]
    notas_corte = st.text_input("Notas del corte", key="notas_corte")

    if pxs_file is not None:
        pxs_bytes = pxs_file.getvalue()
        try:
            sheets = read_pxs_excel(pxs_bytes)
            hoja1_raw = sheets.get("hoja1", pd.DataFrame())
            hoja2026_raw = sheets.get("hoja2026", pd.DataFrame())

            hoja1 = normalize_pxs_hoja1(hoja1_raw) if not hoja1_raw.empty else pd.DataFrame()
            hoja2026 = normalize_pxs_hoja2026(hoja2026_raw) if not hoja2026_raw.empty else pd.DataFrame()

            validation = validate_pxs(hoja1, hoja2026 if not hoja2026.empty else None)
            file_hash = compute_pxs_hash(pxs_bytes)

            if validation.ok:
                st.success(validation.message)
            else:
                st.error(validation.message)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pedidos activos", validation.metadata.get("pedidos_activos_detectados", 0))
            m2.metric("Líneas activas", validation.metadata.get("lineas_activas_detectadas", 0))
            m3.metric("Pedidos enviados", validation.metadata.get("pedidos_enviados_detectados", 0))
            m4.metric("Hash corto", file_hash[:10])

            if validation.warnings:
                for warning in validation.warnings:
                    st.warning(warning)

            st.markdown("**Vista previa de Hoja 1**")
            st.dataframe(_pxs_preview(hoja1), use_container_width=True, hide_index=True)

            with db_session() as conn_check:
                cross = _build_cross_check(conn_check, hoja1)
            cx1, cx2, cx3 = st.columns(3)
            cx1.metric("Activos en Hoja 1", cross["activos"])
            cx2.metric("Cruzan con programa", cross["con_programa"])
            cx3.metric("Sin programa", cross["sin_programa"])

            if not hoja2026.empty:
                st.markdown("**Vista previa de Hoja 2026**")
                st.dataframe(
                    hoja2026[[c for c in ["pedido_id", "cliente", "producto", "cantidad_enviada"] if c in hoja2026.columns]].head(15),
                    use_container_width=True,
                    hide_index=True,
                )

            save_pxs = st.button("Guardar corte PXS", type="primary", key="save_pxs")
            if save_pxs:
                if not validation.ok:
                    st.error("No se puede guardar porque el archivo PXS no pasó la validación.")
                else:
                    try:
                        with db_session() as conn:
                            corte_id = save_pxs_cut(
                                conn,
                                hoja1,
                                hoja2026 if not hoja2026.empty else None,
                                nombre_archivo=pxs_file.name,
                                hash_archivo=file_hash,
                                fecha_corte=fecha_corte.strftime("%Y-%m-%d"),
                                hora_corte=hora_corte.strftime("%H:%M:%S"),
                                notas=notas_corte or None,
                            )
                        st.success(f"Corte guardado correctamente: {pxs_file.name}")
                        st.caption(f"Corte guardado: {corte_id} | Momento: {fecha_corte.strftime('%Y-%m-%d')} {hora_corte.strftime('%H:%M:%S')}")
                    except Exception as exc:
                        st.error(f"No fue posible guardar el corte PXS: {exc}")

        except Exception as exc:
            st.error(f"No fue posible leer el archivo PXS: {exc}")

st.divider()
st.subheader("Últimas cargas guardadas")
with get_connection() as conn:
    recientes_programa = _read_recent_program_loads(conn, limit=10)
    recientes_cortes = _read_recent_pxs_loads(conn, limit=10)

left, right = st.columns(2)
with left:
    st.markdown("**Programa semanal**")
    if recientes_programa.empty:
        st.info("Todavía no hay programas guardados.")
    else:
        st.dataframe(_format_recent_program_loads(recientes_programa), use_container_width=True, hide_index=True)
        opciones_programa = [
            f"V{int(row['id'])} | {row['nombre_archivo']} | {'Activa' if int(row.get('is_active', 1)) == 1 else 'Anulada'}"
            for _, row in recientes_programa.iterrows()
        ]
        sel_programa = st.selectbox("Gestionar versión de programa", options=opciones_programa, key="sel_prog_manage")
        row_programa = recientes_programa.iloc[opciones_programa.index(sel_programa)]
        motivo_programa = st.text_input("Motivo de anulación del programa", key="motivo_programa")
        cpa, cpb = st.columns(2)
        with cpa:
            if st.button("Anular versión", key="anular_programa", disabled=int(row_programa.get('is_active', 1)) == 0):
                with db_session() as conn:
                    set_program_version_active(conn, int(row_programa['id']), False, (motivo_programa or 'Carga anulada por error').strip())
                st.success("Versión de programa anulada. Ya no se usará por defecto en vistas y reportes.")
                st.rerun()
        with cpb:
            if st.button("Reactivar versión", key="reactivar_programa", disabled=int(row_programa.get('is_active', 1)) == 1):
                with db_session() as conn:
                    set_program_version_active(conn, int(row_programa['id']), True, None)
                st.success("Versión de programa reactivada.")
                st.rerun()

with right:
    st.markdown("**Cortes PXS**")
    if recientes_cortes.empty:
        st.info("Todavía no hay cortes PXS guardados.")
    else:
        st.dataframe(_format_recent_pxs_loads(recientes_cortes), use_container_width=True, hide_index=True)
        opciones_corte = [
            f"C{int(row['id'])} | {row['fecha_corte']} {row['hora_corte']} | {row['nombre_archivo']} | {'Activa' if int(row.get('is_active', 1)) == 1 else 'Anulada'}"
            for _, row in recientes_cortes.iterrows()
        ]
        sel_corte = st.selectbox("Gestionar corte PXS", options=opciones_corte, key="sel_corte_manage")
        row_corte = recientes_cortes.iloc[opciones_corte.index(sel_corte)]
        motivo_corte = st.text_input("Motivo de anulación del corte", key="motivo_corte", placeholder="Ej. se cargó el archivo incorrecto")
        cca, ccb = st.columns(2)
        with cca:
            if st.button("Anular corte", key="anular_corte", disabled=int(row_corte.get('is_active', 1)) == 0):
                with db_session() as conn:
                    set_pxs_corte_active(conn, int(row_corte['id']), False, (motivo_corte or 'Carga anulada por error').strip())
                st.success("Corte anulado. Ya no se usará por defecto en paneles ni reportes.")
                st.rerun()
        with ccb:
            if st.button("Reactivar corte", key="reactivar_corte", disabled=int(row_corte.get('is_active', 1)) == 1):
                with db_session() as conn:
                    set_pxs_corte_active(conn, int(row_corte['id']), True, None)
                st.success("Corte reactivado.")
                st.rerun()
