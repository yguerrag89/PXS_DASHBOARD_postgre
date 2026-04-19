from __future__ import annotations

import hashlib
import io
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from core.db import insert_and_get_id, now_iso


PEDIDO_REGEX = re.compile(r"\b([A-Z]{2,4}\d?)[\s\-_/]*0*([0-9]{3,})\b", re.IGNORECASE)


@dataclass
class LoaderResult:
    ok: bool
    message: str
    rows_detected: int
    rows_valid: int
    rows_invalid: int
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


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )


def _normalize_compare_text(value: Any) -> str:
    text = _normalize_text(value) or ""
    return _strip_accents(text).upper()


def _normalize_date(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    try:
        dt = pd.to_datetime(value, errors="coerce", dayfirst=True)
    except Exception:
        return None
    if pd.isna(dt):
        return None
    return dt.strftime("%Y-%m-%d")


def _normalize_semana(value: Any) -> str | None:
    text = _normalize_text(value)
    if not text:
        return None
    text_upper = _normalize_compare_text(text)
    match = re.search(r"SEMANA\s*([0-9]{1,2})", text_upper)
    if match:
        return f"SEMANA {int(match.group(1))}"
    if re.fullmatch(r"[0-9]{1,2}", text_upper):
        return f"SEMANA {int(text_upper)}"
    return text_upper


def _normalize_column_name(col: Any) -> str:
    text = _normalize_text(col) or ""
    text = _strip_accents(text.lower())
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def _normalize_number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        try:
            num = float(value)
            if math.isnan(num):
                return None
            return num
        except Exception:
            return None

    text = str(value).replace(",", "").replace("%", "").strip()
    if not text:
        return None
    try:
        num = float(text)
        if math.isnan(num):
            return None
        return num
    except Exception:
        return None


def _normalize_int_if_possible(value: Any) -> int | float | None:
    n = _normalize_number(value)
    if n is None:
        return None
    if float(n).is_integer():
        return int(n)
    return n


def _looks_like_date(value: Any) -> bool:
    try:
        dt = pd.to_datetime(value, errors="coerce", dayfirst=True)
        return pd.notna(dt)
    except Exception:
        return False


def _extract_date_or_status(value: Any) -> tuple[str | None, str | None]:
    if value is None or pd.isna(value):
        return None, None
    if _looks_like_date(value):
        dt = pd.to_datetime(value, errors="coerce", dayfirst=True)
        if pd.notna(dt):
            return dt.strftime("%Y-%m-%d"), None
    text = _normalize_text(value)
    return None, text


def _extract_pedido_id_from_text(text: Any) -> str | None:
    raw = _normalize_text(text)
    if not raw:
        return None
    match = PEDIDO_REGEX.search(raw.upper())
    if not match:
        return None
    serie = match.group(1).upper()
    digits = re.sub(r"\D", "", match.group(2))
    if not digits:
        return None
    return f"{serie}-{digits.zfill(8)}"


def _format_pedido_id(tipo_doc: Any, folio: Any) -> str | None:
    tipo = _normalize_text(tipo_doc)
    folio_norm = _normalize_int_if_possible(folio)
    if not tipo or folio_norm is None:
        return None
    digits = re.sub(r"\D", "", str(folio_norm))
    if not digits:
        return None
    return f"{tipo.upper()}-{digits.zfill(8)}"


def _guess_program_sheet_name(xl: pd.ExcelFile) -> str:
    """
    Elige la hoja con mayor probabilidad de contener el programa real.
    Primero prioriza nombres sugerentes. Si hay empate o duda, inspecciona
    unas pocas filas y usa la que mejor parezca formato de programa.
    """
    candidates = xl.sheet_names[:]
    scored: list[tuple[int, str]] = []

    for name in candidates:
        lowered = _normalize_column_name(name)
        score = 0
        if "program" in lowered:
            score += 6
        if "semana" in lowered:
            score += 5
        if "venta" in lowered:
            score += 2
        if "entrega" in lowered:
            score += 2
        try:
            preview = xl.parse(sheet_name=name, header=None, nrows=25)
            preview_score = _score_program_like_sheet(preview)
        except Exception:
            preview_score = -100
        scored.append((score + preview_score, name))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1] if scored else xl.sheet_names[0]


def _score_program_like_sheet(df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return -100

    score = 0
    sample_rows = min(len(df), 25)
    for idx in range(sample_rows):
        row = df.iloc[idx]
        semana, _ = _extract_semana_and_range_from_row(row)
        if semana is not None:
            score += 8
        if _is_header_row(row):
            score += 12
    return score


def read_programa_excel(path_or_buffer: str | Path | bytes | io.BytesIO) -> pd.DataFrame:
    if isinstance(path_or_buffer, (str, Path)):
        xl = pd.ExcelFile(path_or_buffer)
    elif isinstance(path_or_buffer, bytes):
        xl = pd.ExcelFile(io.BytesIO(path_or_buffer))
    else:
        xl = pd.ExcelFile(path_or_buffer)
    sheet_name = _guess_program_sheet_name(xl)
    return xl.parse(sheet_name=sheet_name, header=None)


# -----------------------------
# Parsing especializado flexible para el programa real
# -----------------------------
EXCLUDED_TIPO = {
    "PEDIDO",
    "PROD",
    "LOGIS",
    "VTAS",
    "CANT",
    "INGRESO",
    "STD SOLICITADAS",
    "STD POR FABRICAR",
    "%",
    "PXS",
}


def _extract_semana_and_range_from_row(row: pd.Series) -> tuple[str | None, str | None]:
    for value in row.tolist():
        text = _normalize_text(value)
        if not text:
            continue
        match = re.match(r"^\s*SEMANA\s+(\d+)\s*(.*)$", text, flags=re.IGNORECASE)
        if match:
            semana = f"SEMANA {int(match.group(1))}"
            rango = _normalize_text(match.group(2))
            return semana, rango
    return None, None


def _is_header_row(row: pd.Series) -> bool:
    values = [_normalize_compare_text(v) for v in row.tolist() if not pd.isna(v)]
    if not values:
        return False
    tokens = set(v for v in values if v)
    score = 0
    for token in ["PEDIDO", "CANT", "INGRESO", "STD SOLICITADAS", "STD POR FABRICAR", "%", "PXS", "PROD", "LOGIS"]:
        if token in tokens:
            score += 1
    return score >= 6


def _build_column_map(row: pd.Series) -> dict[str, int | None]:
    values = [_normalize_compare_text(v) for v in row.tolist()]

    def _find(token: str) -> int | None:
        return next((i for i, v in enumerate(values) if v == token), None)

    idx_cant = _find("CANT")
    idx_ingreso = _find("INGRESO")
    idx_std_sol = _find("STD SOLICITADAS")
    idx_std_fab = _find("STD POR FABRICAR")
    idx_pct = _find("%")
    idx_pxs = _find("PXS")
    idx_vtas = _find("VTAS")
    idx_prod = _find("PROD")
    idx_logis = _find("LOGIS")

    tipo_doc = None
    folio = None
    cliente = None

    if idx_cant is not None and idx_cant >= 3:
        tipo_doc = idx_cant - 3
        folio = idx_cant - 2
        cliente = idx_cant - 1
    else:
        idx_pedido = [i for i, v in enumerate(values) if v == "PEDIDO"]
        if idx_pedido:
            tipo_doc = idx_pedido[0]
        if len(idx_pedido) >= 2:
            folio = idx_pedido[1]
        if folio is not None and idx_cant is not None and folio + 1 < idx_cant:
            cliente = folio + 1

    observaciones = idx_logis + 1 if idx_logis is not None and idx_logis + 1 < len(values) else None

    return {
        "tipo_doc": tipo_doc,
        "folio": folio,
        "cliente": cliente,
        "cantidad": idx_cant,
        "ingreso": idx_ingreso,
        "std_solicitadas": idx_std_sol,
        "std_por_fabricar": idx_std_fab,
        "porcentaje_avance": idx_pct,
        "pxs_pendiente": idx_pxs,
        "vtas": idx_vtas,
        "prod": idx_prod,
        "logis": idx_logis,
        "observaciones": observaciones,
    }


def _get_value(row: pd.Series, idx: int | None) -> Any:
    if idx is None or idx >= len(row):
        return None
    return row.iloc[idx]


def _is_real_program_row_flexible(row: pd.Series, colmap: dict[str, int | None]) -> bool:
    tipo = _normalize_text(_get_value(row, colmap.get("tipo_doc")))
    folio = _get_value(row, colmap.get("folio"))
    cliente = _normalize_text(_get_value(row, colmap.get("cliente")))
    cantidad = _get_value(row, colmap.get("cantidad"))

    if not tipo:
        return False
    if _normalize_compare_text(tipo) in EXCLUDED_TIPO:
        return False
    if _normalize_number(folio) is None:
        return False
    if not cliente:
        return False
    if _normalize_number(cantidad) is None:
        return False
    return True


def _normalize_percentage(value: Any) -> float | None:
    n = _normalize_number(value)
    if n is None:
        return None
    if 1 < n <= 100:
        return n / 100.0
    return float(n)


def _parse_structured_program(raw_df: pd.DataFrame) -> pd.DataFrame:
    registros: list[dict[str, Any]] = []
    semana_actual: str | None = None
    rango_actual: str | None = None
    colmap: dict[str, int | None] | None = None

    for _, row in raw_df.iterrows():
        semana_detectada, rango_detectado = _extract_semana_and_range_from_row(row)
        if semana_detectada is not None:
            semana_actual, rango_actual = semana_detectada, rango_detectado
            continue

        if _is_header_row(row):
            colmap = _build_column_map(row)
            continue

        if colmap is None:
            continue

        if not _is_real_program_row_flexible(row, colmap):
            continue

        tipo_doc = _normalize_text(_get_value(row, colmap.get("tipo_doc")))
        folio = _normalize_int_if_possible(_get_value(row, colmap.get("folio")))
        cliente = _normalize_text(_get_value(row, colmap.get("cliente")))
        cantidad = _normalize_number(_get_value(row, colmap.get("cantidad")))
        ingreso = _normalize_text(_get_value(row, colmap.get("ingreso")))

        porcentaje_avance = _normalize_percentage(_get_value(row, colmap.get("porcentaje_avance")))
        pxs_pendiente = _normalize_number(_get_value(row, colmap.get("pxs_pendiente")))

        fecha_prod, estatus_prod = _extract_date_or_status(_get_value(row, colmap.get("prod")))
        fecha_logis, estatus_logis = _extract_date_or_status(_get_value(row, colmap.get("logis")))
        observaciones = _normalize_text(_get_value(row, colmap.get("observaciones")))

        pedido_id = _format_pedido_id(tipo_doc, folio)

        if pxs_pendiente is None and cantidad is not None and porcentaje_avance is not None:
            pxs_pendiente = round(cantidad * (1 - porcentaje_avance), 2)

        raw_record = {
            "semana": semana_actual,
            "rango_semana": rango_actual,
            "tipo_doc": tipo_doc,
            "folio": folio,
            "pedido_id": pedido_id,
            "cliente": cliente,
            "cantidad": cantidad,
            "ingreso": ingreso,
            "porcentaje_avance": porcentaje_avance,
            "pxs_pendiente": pxs_pendiente,
            "fecha_produccion": fecha_prod,
            "estatus_prod": estatus_prod,
            "fecha_logistica": fecha_logis,
            "estatus_logis": estatus_logis,
            "observacion_inconveniente": observaciones,
        }
        registros.append(raw_record)

    if not registros:
        return pd.DataFrame()

    df = pd.DataFrame(registros)
    std_cols = [
        "pedido_id",
        "cliente",
        "semana",
        "fecha_produccion",
        "fecha_logistica",
        "observacion_inconveniente",
    ]
    normalized = df[std_cols].copy()
    normalized["raw_json"] = [json.dumps(r, ensure_ascii=False, default=str) for r in df.to_dict(orient="records")]
    return normalized.sort_values(by=["semana", "pedido_id"], na_position="last").reset_index(drop=True)


# -----------------------------
# Fallback genérico
# -----------------------------
def _find_best_header_row(raw_df: pd.DataFrame) -> int:
    expected_tokens = {
        "pedido", "cliente", "semana", "produccion", "logistica",
        "observacion", "inconveniente", "documento", "folio", "serie",
    }
    best_row = 0
    best_score = -1
    sample_rows = min(len(raw_df), 25)
    for idx in range(sample_rows):
        values = [_normalize_column_name(v) for v in raw_df.iloc[idx].tolist()]
        row_text = " ".join(v for v in values if v)
        score = sum(1 for token in expected_tokens if token in row_text)
        if score > best_score:
            best_score = score
            best_row = idx
    return best_row


def _flatten_blocks(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    clean = clean.dropna(how="all").reset_index(drop=True)
    return clean


def _normalize_program_generic(raw_df: pd.DataFrame) -> pd.DataFrame:
    raw_df = _flatten_blocks(raw_df)
    if raw_df.empty:
        return pd.DataFrame(columns=[
            "pedido_id", "cliente", "semana", "fecha_produccion",
            "fecha_logistica", "observacion_inconveniente", "raw_json"
        ])
    header_row = _find_best_header_row(raw_df)
    headers = [_normalize_column_name(v) or f"col_{i}" for i, v in enumerate(raw_df.iloc[header_row].tolist())]
    df = raw_df.iloc[header_row + 1 :].copy()
    df.columns = headers
    df = df.dropna(how="all").reset_index(drop=True)

    rename_map = {
        "id_pedido": "pedido_id",
        "pedido": "pedido_id",
        "pedido_cliente": "pedido_id",
        "cliente": "cliente",
        "nombre_cliente": "cliente",
        "semana": "semana",
        "sem": "semana",
        "fecha_produccion": "fecha_produccion",
        "produccion": "fecha_produccion",
        "fecha_prod": "fecha_produccion",
        "fecha_logistica": "fecha_logistica",
        "logistica": "fecha_logistica",
        "fecha_entrega": "fecha_logistica",
        "observacion": "observacion_inconveniente",
        "observaciones": "observacion_inconveniente",
        "inconveniente": "observacion_inconveniente",
        "observacion_inconveniente": "observacion_inconveniente",
        "serie_documento": "tipo_doc",
        "serie": "tipo_doc",
        "tipo_doc": "tipo_doc",
        "documento": "documento",
        "folio": "folio",
    }
    df = df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map})

    for col in ["cliente", "observacion_inconveniente", "tipo_doc", "documento", "folio"]:
        if col in df.columns:
            df[col] = df[col].map(_normalize_text)

    if "semana" in df.columns:
        df["semana"] = df["semana"].map(_normalize_semana)
    else:
        df["semana"] = None
    if "fecha_produccion" in df.columns:
        df["fecha_produccion"] = df["fecha_produccion"].map(_normalize_date)
    else:
        df["fecha_produccion"] = None
    if "fecha_logistica" in df.columns:
        df["fecha_logistica"] = df["fecha_logistica"].map(_normalize_date)
    else:
        df["fecha_logistica"] = None
    if "pedido_id" in df.columns:
        df["pedido_id"] = df["pedido_id"].map(_extract_pedido_id_from_text)
    else:
        df["pedido_id"] = None

    if "pedido_id" in df.columns:
        missing_mask = df["pedido_id"].isna()
        if missing_mask.any():
            def _row_to_pid(r: pd.Series) -> str | None:
                pid = _format_pedido_id(r.get("tipo_doc"), r.get("folio") or r.get("documento"))
                return pid or _extract_pedido_id_from_text(r.to_json())
            df.loc[missing_mask, "pedido_id"] = df[missing_mask].apply(_row_to_pid, axis=1)

    std_cols = [
        "pedido_id",
        "cliente",
        "semana",
        "fecha_produccion",
        "fecha_logistica",
        "observacion_inconveniente",
    ]
    for col in std_cols:
        if col not in df.columns:
            df[col] = None

    raw_records = df.to_dict(orient="records")
    normalized = df[std_cols].copy()
    normalized["raw_json"] = [json.dumps(r, ensure_ascii=False, default=str) for r in raw_records]
    return normalized.dropna(how="all").reset_index(drop=True)


def normalize_programa(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Primero intenta el parser especializado flexible para el formato real del programa.
    Si no obtiene resultados útiles, cae al parser genérico.
    """
    specialized = _parse_structured_program(raw_df)
    if not specialized.empty and specialized["pedido_id"].notna().sum() >= max(1, len(specialized) * 0.8):
        return specialized
    return _normalize_program_generic(raw_df)


def validate_programa(df: pd.DataFrame) -> LoaderResult:
    warnings: list[str] = []
    rows_detected = len(df)
    if rows_detected == 0:
        return LoaderResult(False, "No se detectaron filas útiles en el programa.", 0, 0, 0, [], {})

    valid_mask = df["pedido_id"].notna()
    rows_valid = int(valid_mask.sum())
    rows_invalid = int((~valid_mask).sum())

    if rows_valid == 0:
        return LoaderResult(False, "No fue posible construir pedido_id en ninguna fila del programa.", rows_detected, 0, rows_invalid, [], {})

    sin_semana = int(df["semana"].isna().sum())
    sin_fecha_produccion = int(df["fecha_produccion"].isna().sum())
    sin_fecha_logistica = int(df["fecha_logistica"].isna().sum())

    if sin_semana > 0:
        warnings.append(f"Hay {sin_semana} pedido(s) sin semana.")
    if sin_fecha_produccion > 0:
        warnings.append(f"Hay {sin_fecha_produccion} pedido(s) sin fecha de producción.")
    if sin_fecha_logistica > 0:
        warnings.append(f"Hay {sin_fecha_logistica} pedido(s) sin fecha de logística.")
    if rows_invalid > 0:
        warnings.append(f"Hay {rows_invalid} fila(s) inválidas sin pedido_id.")

    return LoaderResult(
        ok=True,
        message="Programa validado correctamente.",
        rows_detected=rows_detected,
        rows_valid=rows_valid,
        rows_invalid=rows_invalid,
        warnings=warnings,
        metadata={
            "sin_semana": sin_semana,
            "sin_fecha_produccion": sin_fecha_produccion,
            "sin_fecha_logistica": sin_fecha_logistica,
        },
    )


def save_programa(
    conn,
    df: pd.DataFrame,
    *,
    nombre_archivo: str,
    hash_archivo: str,
    notas: str | None = None,
) -> int:
    exists = conn.execute(
        "SELECT id FROM programa_versiones WHERE hash_archivo = ? LIMIT 1",
        (hash_archivo,),
    ).fetchone()
    if exists is not None:
        raise ValueError("Este archivo de programa ya fue cargado anteriormente.")

    version_id = insert_and_get_id(
        conn,
        """
        INSERT INTO programa_versiones (nombre_archivo, hash_archivo, fecha_carga, notas)
        VALUES (?, ?, ?, ?)
        """,
        (nombre_archivo, hash_archivo, now_iso(), notas),
    )

    rows = []
    for _, row in df.iterrows():
        if not row.get("pedido_id"):
            continue
        rows.append(
            (
                version_id,
                row.get("pedido_id"),
                row.get("cliente"),
                row.get("semana"),
                row.get("fecha_produccion"),
                row.get("fecha_logistica"),
                row.get("observacion_inconveniente"),
                row.get("raw_json"),
            )
        )

    conn.executemany(
        """
        INSERT INTO programa_pedidos (
            version_id,
            pedido_id,
            cliente,
            semana,
            fecha_produccion,
            fecha_logistica,
            observacion_inconveniente,
            raw_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    return version_id
