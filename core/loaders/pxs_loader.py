from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from core.db import insert_and_get_id, now_iso


PEDIDO_REGEX = re.compile(r"\b([A-Z]{2,4}\d?)[\s\-_/]*0*([0-9]{3,})\b", re.IGNORECASE)


@dataclass
class PXSLoaderResult:
    ok: bool
    message: str
    hoja1_rows: int
    hoja2026_rows: int
    warnings: list[str]
    metadata: dict[str, Any]


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _normalize_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text or None


def _normalize_numeric(value: Any) -> float:
    if value is None or pd.isna(value):
        return 0.0
    if isinstance(value, str):
        value = value.replace(",", "").strip()
        if value == "":
            return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def _normalize_column_name(col: Any) -> str:
    text = _normalize_text(col) or ""
    text = text.lower()
    text = (
        text.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ñ", "n")
    )
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def _extract_pedido_id_from_text(text: Any) -> str | None:
    raw = _normalize_text(text)
    if not raw:
        return None
    match = PEDIDO_REGEX.search(raw.upper())
    if not match:
        return None
    serie = match.group(1).upper()
    folio = match.group(2).zfill(6)
    return f"{serie}-{folio.zfill(8)}"


def _build_pedido_id_from_row(row: pd.Series) -> str | None:
    tipo_doc = _normalize_text(
        row.get("serie_documento")
        or row.get("tipo_doc")
        or row.get("tipo_documento")
        or row.get("serie")
    )
    documento = _normalize_text(row.get("documento") or row.get("folio"))
    if tipo_doc and documento:
        digits = re.sub(r"\D", "", documento)
        if digits:
            return f"{tipo_doc.upper()}-{digits.zfill(8)}"
    for value in row.values.tolist():
        pedido = _extract_pedido_id_from_text(value)
        if pedido:
            return pedido
    return None


def _extract_producto_from_row(row: pd.Series) -> str | None:
    direct = _normalize_text(row.get("producto"))
    if direct:
        return direct
    descripcion = _normalize_text(row.get("descripcion") or row.get("raw_descripcion"))
    if not descripcion:
        return None
    if "/" in descripcion:
        right = descripcion.split("/", 1)[1].strip()
        return right or descripcion
    return descripcion


def _extract_cliente_from_row(row: pd.Series) -> str | None:
    for key in ["cliente", "clientes", "nombre_cliente"]:
        val = _normalize_text(row.get(key))
        if val:
            return val
    return None


def _guess_sheet_names(xl: pd.ExcelFile) -> tuple[str | None, str | None]:
    hoja1 = None
    hoja2026 = None
    for name in xl.sheet_names:
        lowered = name.strip().lower()
        if lowered in {"hoja 1", "hoja1"}:
            hoja1 = name
        elif re.fullmatch(r"20\d{2}", lowered):
            hoja2026 = name
    if hoja1 is None and xl.sheet_names:
        hoja1 = xl.sheet_names[0]
    if hoja2026 is None:
        for name in xl.sheet_names:
            if "2026" in name.lower():
                hoja2026 = name
                break
    return hoja1, hoja2026


def read_pxs_excel(path_or_buffer: str | Path | bytes | io.BytesIO) -> dict[str, pd.DataFrame]:
    if isinstance(path_or_buffer, (str, Path)):
        xl = pd.ExcelFile(path_or_buffer)
    elif isinstance(path_or_buffer, bytes):
        xl = pd.ExcelFile(io.BytesIO(path_or_buffer))
    else:
        xl = pd.ExcelFile(path_or_buffer)
    hoja1_name, hoja2026_name = _guess_sheet_names(xl)
    result: dict[str, pd.DataFrame] = {}
    if hoja1_name is not None:
        result["hoja1"] = xl.parse(sheet_name=hoja1_name, header=None)
    if hoja2026_name is not None:
        result["hoja2026"] = xl.parse(sheet_name=hoja2026_name, header=None)
    return result


def _find_best_header_row(raw_df: pd.DataFrame, expected_tokens: set[str]) -> int:
    best_row = 0
    best_score = -1
    sample_rows = min(len(raw_df), 30)
    for idx in range(sample_rows):
        values = [_normalize_column_name(v) for v in raw_df.iloc[idx].tolist()]
        row_text = " ".join(v for v in values if v)
        score = sum(1 for token in expected_tokens if token in row_text)
        if score > best_score:
            best_score = score
            best_row = idx
    return best_row


def _prepare_sheet(raw_df: pd.DataFrame, expected_tokens: set[str]) -> pd.DataFrame:
    raw_df = raw_df.dropna(how="all").reset_index(drop=True)
    if raw_df.empty:
        return pd.DataFrame()
    header_row = _find_best_header_row(raw_df, expected_tokens)
    headers = [_normalize_column_name(v) or f"col_{i}" for i, v in enumerate(raw_df.iloc[header_row].tolist())]
    df = raw_df.iloc[header_row + 1 :].copy()
    df.columns = headers
    return df.dropna(how="all").reset_index(drop=True)


def normalize_pxs_hoja1(raw_df: pd.DataFrame) -> pd.DataFrame:
    expected_tokens = {
        "cliente", "descripcion", "cantidad", "existente",
        "pedido_faltante", "documento", "serie_documento", "producto"
    }
    df = _prepare_sheet(raw_df, expected_tokens)
    if df.empty:
        return df

    rename_map = {
        "pedido_faltante": "faltante",
        "cantidad_pedida": "cantidad",
        "clientes": "cliente",
        "nombre_cliente": "cliente",
        "descripcion_del_producto": "descripcion",
        "serie": "serie_documento",
        "tipo_doc": "serie_documento",
        "folio": "documento",
    }
    df = df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map})

    df["pedido_id"] = df["pedido_id"].map(_extract_pedido_id_from_text) if "pedido_id" in df.columns else None
    missing_mask = df["pedido_id"].isna()
    if missing_mask.any():
        df.loc[missing_mask, "pedido_id"] = df[missing_mask].apply(_build_pedido_id_from_row, axis=1)

    df["cliente"] = df.apply(_extract_cliente_from_row, axis=1)
    df["producto"] = df.apply(_extract_producto_from_row, axis=1)
    df["cantidad"] = df.get("cantidad", pd.Series(dtype=float)).map(_normalize_numeric) if "cantidad" in df.columns else 0.0
    df["existente"] = df.get("existente", pd.Series(dtype=float)).map(_normalize_numeric) if "existente" in df.columns else 0.0
    if "faltante" in df.columns:
        df["faltante"] = df["faltante"].map(_normalize_numeric)
    else:
        df["faltante"] = (df["cantidad"] - df["existente"]).clip(lower=0)

    df["raw_descripcion"] = df.get("descripcion", None)
    raw_records = df.to_dict(orient="records")
    std_cols = [
        "pedido_id",
        "cliente",
        "producto",
        "cantidad",
        "existente",
        "faltante",
        "raw_descripcion",
    ]
    normalized = df[std_cols].copy()
    normalized["raw_json"] = [json.dumps(r, ensure_ascii=False, default=str) for r in raw_records]
    return normalized[normalized["pedido_id"].notna()].reset_index(drop=True)


def normalize_pxs_hoja2026(raw_df: pd.DataFrame) -> pd.DataFrame:
    expected_tokens = {
        "cliente", "descripcion", "documento", "serie_documento",
        "existente", "enviado", "cantidad"
    }
    df = _prepare_sheet(raw_df, expected_tokens)
    if df.empty:
        return df

    rename_map = {
        "clientes": "cliente",
        "nombre_cliente": "cliente",
        "descripcion_del_producto": "descripcion",
        "serie": "serie_documento",
        "tipo_doc": "serie_documento",
        "folio": "documento",
    }
    df = df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map})

    # Consolidar la cantidad enviada sin crear columnas duplicadas.
    # En la hoja 2026 real suelen coexistir CANTIDAD, EXISTENTE y a veces ENVIADO.
    # Para esta app la hoja 2026 se usa principalmente como validación de enviados.
    qty_candidates = [c for c in ["enviado", "existente", "cantidad"] if c in df.columns]
    if qty_candidates:
        qty_df = df[qty_candidates].apply(lambda s: s.map(_normalize_numeric))
        cantidad_enviada = qty_df.iloc[:, 0].copy()
        for col in qty_df.columns[1:]:
            cantidad_enviada = cantidad_enviada.where(cantidad_enviada > 0, qty_df[col])
        df["cantidad_enviada"] = cantidad_enviada.fillna(0.0)
    else:
        df["cantidad_enviada"] = 0.0

    df["pedido_id"] = df["pedido_id"].map(_extract_pedido_id_from_text) if "pedido_id" in df.columns else None
    missing_mask = df["pedido_id"].isna()
    if missing_mask.any():
        df.loc[missing_mask, "pedido_id"] = df[missing_mask].apply(_build_pedido_id_from_row, axis=1)

    df["cliente"] = df.apply(_extract_cliente_from_row, axis=1)
    df["producto"] = df.apply(_extract_producto_from_row, axis=1)
    df["cantidad_enviada"] = df["cantidad_enviada"].map(_normalize_numeric)

    df["raw_descripcion"] = df.get("descripcion", None)
    raw_records = df.to_dict(orient="records")
    std_cols = [
        "pedido_id",
        "cliente",
        "producto",
        "cantidad_enviada",
        "raw_descripcion",
    ]
    normalized = df[std_cols].copy()
    normalized["raw_json"] = [json.dumps(r, ensure_ascii=False, default=str) for r in raw_records]
    return normalized[normalized["pedido_id"].notna()].reset_index(drop=True)


def validate_pxs(df_hoja1: pd.DataFrame, df_hoja2026: pd.DataFrame | None = None) -> PXSLoaderResult:
    warnings: list[str] = []
    hoja1_rows = 0 if df_hoja1 is None else len(df_hoja1)
    hoja2026_rows = 0 if df_hoja2026 is None else len(df_hoja2026)

    if df_hoja1 is None or df_hoja1.empty:
        return PXSLoaderResult(False, "Hoja 1 está vacía o no se pudo leer.", 0, hoja2026_rows, [], {})

    invalid_h1 = int(df_hoja1["pedido_id"].isna().sum()) if "pedido_id" in df_hoja1.columns else hoja1_rows
    if invalid_h1 > 0:
        warnings.append(f"Hay {invalid_h1} fila(s) inválidas en Hoja 1 sin pedido_id.")
    if df_hoja2026 is None or df_hoja2026.empty:
        warnings.append("Hoja 2026 no disponible; solo se cargará Hoja 1.")

    pedidos_activos = int(df_hoja1["pedido_id"].nunique()) if "pedido_id" in df_hoja1.columns else 0
    pedidos_enviados = (
        int(df_hoja2026["pedido_id"].nunique())
        if df_hoja2026 is not None and not df_hoja2026.empty and "pedido_id" in df_hoja2026.columns
        else 0
    )

    return PXSLoaderResult(
        ok=True,
        message="PXS validado correctamente.",
        hoja1_rows=hoja1_rows,
        hoja2026_rows=hoja2026_rows,
        warnings=warnings,
        metadata={
            "pedidos_activos_detectados": pedidos_activos,
            "lineas_activas_detectadas": hoja1_rows,
            "pedidos_enviados_detectados": pedidos_enviados,
        },
    )


def save_pxs_cut(
    conn,
    df_hoja1: pd.DataFrame,
    df_hoja2026: pd.DataFrame | None,
    *,
    nombre_archivo: str,
    hash_archivo: str,
    fecha_corte: str,
    hora_corte: str,
    notas: str | None = None,
) -> int:
    exists = conn.execute(
        "SELECT id FROM pxs_cortes WHERE hash_archivo = ? LIMIT 1",
        (hash_archivo,),
    ).fetchone()
    if exists is not None:
        raise ValueError("Este archivo PXS ya fue cargado anteriormente.")

    pedidos_activos_detectados = int(df_hoja1["pedido_id"].nunique()) if not df_hoja1.empty else 0
    lineas_activas_detectadas = len(df_hoja1)
    pedidos_enviados_detectados = int(df_hoja2026["pedido_id"].nunique()) if df_hoja2026 is not None and not df_hoja2026.empty else 0

    corte_id = insert_and_get_id(
        conn,
        """
        INSERT INTO pxs_cortes (
            nombre_archivo,
            hash_archivo,
            fecha_corte,
            hora_corte,
            fecha_carga,
            pedidos_activos_detectados,
            lineas_activas_detectadas,
            pedidos_enviados_detectados,
            notas
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            nombre_archivo,
            hash_archivo,
            fecha_corte,
            hora_corte,
            now_iso(),
            pedidos_activos_detectados,
            lineas_activas_detectadas,
            pedidos_enviados_detectados,
            notas,
        ),
    )

    activos_rows = []
    for _, row in df_hoja1.iterrows():
        activos_rows.append(
            (
                corte_id,
                row.get("pedido_id"),
                row.get("cliente"),
                row.get("producto"),
                float(row.get("cantidad", 0.0) or 0.0),
                float(row.get("existente", 0.0) or 0.0),
                float(row.get("faltante", 0.0) or 0.0),
                row.get("raw_descripcion"),
                row.get("raw_json"),
            )
        )

    conn.executemany(
        """
        INSERT INTO pxs_activos_lineas (
            corte_id,
            pedido_id,
            cliente,
            producto,
            cantidad,
            existente,
            faltante,
            raw_descripcion,
            raw_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        activos_rows,
    )

    if df_hoja2026 is not None and not df_hoja2026.empty:
        enviados_rows = []
        for _, row in df_hoja2026.iterrows():
            enviados_rows.append(
                (
                    corte_id,
                    row.get("pedido_id"),
                    row.get("cliente"),
                    row.get("producto"),
                    float(row.get("cantidad_enviada", 0.0) or 0.0),
                    row.get("raw_descripcion"),
                    row.get("raw_json"),
                )
            )

        conn.executemany(
            """
            INSERT INTO pxs_enviados_lineas (
                corte_id,
                pedido_id,
                cliente,
                producto,
                cantidad_enviada,
                raw_descripcion,
                raw_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            enviados_rows,
        )

    return corte_id
