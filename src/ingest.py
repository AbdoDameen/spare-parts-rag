"""
Ingest module — reads Excel spare parts files, auto-detects schema,
embeds descriptions, and stores in ChromaDB.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config import load_config
from src.db import VectorDB
from src.embedder import Embedder


# Column name keywords for auto-detection (lowercased, stripped)
_PART_NUMBER_KEYS = {"no", "code", "part no", "parts no", "part number", "parts number",
                     "new part no", "old part number", "sku", "item code(物料代码)",
                     "part no.", "零件编号", "part number", "物料代码"}
_DESCRIPTION_KEYS = {"description", "part name", "english name", "material name",
                     "description in english", "description（规格型号）",
                     "material name(物料名称)", "物料描述", "物料名称"}
_QUANTITY_KEYS = {"qty", "quantity", "qty.", "quantity（单台）", "qty "}
_MODEL_KEYS = {"model", "nsr model", " model", "validity"}


def _normalize_col(name: str) -> str:
    """Normalize a column name for keyword matching."""
    n = name.strip().lower()
    n = re.sub(r"[^a-z0-9\s()（）]", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def _detect_header_row(df: pd.DataFrame) -> int:
    """
    Find the row that contains column headers by looking for known keywords.
    Returns the row index (0-based).
    """
    for i in range(min(5, len(df))):
        row_vals = [str(v).strip().lower() for v in df.iloc[i].tolist() if pd.notna(v)]
        keywords = _PART_NUMBER_KEYS | _DESCRIPTION_KEYS | _QUANTITY_KEYS
        hits = 0
        for v in row_vals:
            norm = _normalize_col(v)
            if norm in keywords:
                hits += 1
        if hits >= 2:
            return i
    return 0


def _detect_column_mapping(columns: list[str]) -> dict[str, Optional[int]]:
    """
    Map canonical field names to column indices.
    Works on the pandas column names AFTER header row is set.
    Returns dict like {"part_number": 1, "description": 2, ...}
    """
    mapping: dict[str, Optional[int]] = {
        "part_number": None,
        "description": None,
        "quantity": None,
        "model": None,
    }

    for i, raw_name in enumerate(columns):
        name = raw_name.strip() if raw_name and raw_name != "nan" else ""
        norm = _normalize_col(name)

        for key in mapping:
            if mapping[key] is not None:
                continue

            if key == "part_number":
                if norm in _PART_NUMBER_KEYS or any(k in norm for k in {"part no", "零件编号", "物料代码"}):
                    mapping[key] = i
            elif key == "description":
                if norm in _DESCRIPTION_KEYS or any(k in norm for k in {"description", "part name", "物料名称", "物料描述"}):
                    mapping[key] = i
            elif key == "quantity":
                if norm in _QUANTITY_KEYS or "qty" in norm or "quantity" in norm:
                    mapping[key] = i
            elif key == "model":
                if norm in _MODEL_KEYS or norm in {"model", "validity"}:
                    mapping[key] = i

    # Fallback: if part_number not found, try columns with "number" or "code"
    if mapping["part_number"] is None:
        for i, name in enumerate(columns):
            norm = _normalize_col(name)
            if "number" in norm or "code" in norm or "no" in norm or "零件编号" in norm:
                mapping["part_number"] = i
                break

    # Fallback: if description not found, try anything with "name" or "desc"
    if mapping["description"] is None:
        for i, name in enumerate(columns):
            norm = _normalize_col(name)
            if "name" in norm or "desc" in norm or "物料" in norm:
                mapping["description"] = i
                break

    return mapping


def _extract_model_from_filename(fname: str) -> str:
    """Try to extract a model code from the filename."""
    name = Path(fname).stem
    # Remove common suffixes
    name = re.sub(r"(?i)\s*part(s)?\s*list\s*", "", name)
    name = re.sub(r"(?i)\s*spare\s+", "", name)
    name = re.sub(r"\s*\(.*?\)\s*", "", name)
    name = name.strip().rstrip("_ ")
    return name if name else fname


def _build_part_document(row: pd.Series, col_idx: dict, model: str) -> tuple[str, str, dict]:
    """Build a search document from a row. Returns (part_id, document_text, metadata_dict)."""
    part_no = ""
    desc = ""
    qty = ""

    if col_idx.get("part_number") is not None:
        val = str(row.iloc[col_idx["part_number"]]) if col_idx["part_number"] < len(row) else ""
        val = val.strip().lstrip("'").lstrip("=") if val != "nan" else ""
        part_no = val

    if col_idx.get("description") is not None:
        val = str(row.iloc[col_idx["description"]]) if col_idx["description"] < len(row) else ""
        val = val.strip() if val != "nan" else ""
        desc = val

    if col_idx.get("quantity") is not None:
        val = str(row.iloc[col_idx["quantity"]]) if col_idx["quantity"] < len(row) else ""
        val = val.strip() if val != "nan" else ""
        qty = val

    # Check for model in an explicit column
    model_col = col_idx.get("model")
    if model_col is not None:
        val = str(row.iloc[model_col]) if model_col < len(row) else ""
        if val and val != "nan" and val.strip():
            model = val.strip()

    # Use part number as ID, or generate one
    part_id = part_no if part_no else str(uuid.uuid4())

    # Build the searchable document text
    doc_parts = []
    if part_no:
        doc_parts.append(f"Part: {part_no}")
    if desc:
        doc_parts.append(f"Description: {desc}")
    if model:
        doc_parts.append(f"Model: {model}")

    document = " | ".join(doc_parts)

    # Build metadata
    metadata: dict[str, Any] = {
        "part_number": part_no,
        "description": desc,
        "model": model,
        "source_file": "",
    }
    if qty:
        try:
            metadata["quantity"] = int(float(qty))
        except (ValueError, TypeError):
            metadata["quantity"] = qty

    return part_id, document, metadata


def ingest_single_file(
    path: Path,
    embedder: Embedder,
    db: VectorDB,
    column_mappings: Optional[dict] = None,
    batch_callback=None,
) -> int:
    """Ingest one Excel file into the vector store. Returns the number of parts ingested."""
    ext = path.suffix.lower()
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"

    try:
        # Read raw to detect header row
        df_raw = pd.read_excel(path, engine=engine, header=None)
    except Exception as e:
        print(f"  ⚠ Could not read: {e}")
        return 0

    header_row = _detect_header_row(df_raw)

    # Re-read with the correct header
    df = pd.read_excel(path, engine=engine, header=header_row)
    df = df.dropna(how="all").reset_index(drop=True)

    if df.empty:
        print(f"  ⚠ Empty file: {path.name}")
        return 0

    # Detect column mapping from the pandas column names
    col_names = list(df.columns.astype(str))
    col_idx = _detect_column_mapping(col_names)

    print(f"  Columns: {col_names}")
    print(f"  Mapped → part_number:col[{col_idx['part_number']}], "
          f"description:col[{col_idx['description']}], "
          f"quantity:col[{col_idx['quantity']}]")

    model = _extract_model_from_filename(path.name)

    # Build (id, document, metadata) per row
    parts = []
    for idx, row in df.iterrows():
        # Skip rows where part_number AND description are both empty
        pn_idx = col_idx.get("part_number")
        desc_idx = col_idx.get("description")
        has_part = pn_idx is not None and str(row.iloc[pn_idx]).strip() not in ("", "nan")
        has_desc = desc_idx is not None and str(row.iloc[desc_idx]).strip() not in ("", "nan")
        if not has_part and not has_desc:
            continue

        part_id, document, metadata = _build_part_document(row, col_idx, model)
        metadata["source_file"] = path.name

        if not document.strip():
            continue

        parts.append((part_id, document, metadata))

    if not parts:
        print(f"  ⚠ No parseable parts in {path.name}")
        return 0

    # Split into batches for embedding
    ids = [p[0] for p in parts]
    documents = [p[1] for p in parts]
    metadatas = [p[2] for p in parts]

    print(f"  Embedding {len(documents)} parts...")
    embeddings = embedder.encode(documents)

    print(f"  Storing in vector DB...")
    # Ensure unique IDs
    seen = set()
    deduped_ids = []
    for i, pid in enumerate(ids):
        if pid in seen:
            pid = f"{pid}_{i}"
        seen.add(pid)
        deduped_ids.append(pid)

    db.add_parts(deduped_ids, embeddings, metadatas, documents)

    if batch_callback:
        batch_callback(path.name, len(parts))

    return len(parts)


def ingest_directory(
    source_dir: str,
    embedder: Embedder,
    db: VectorDB,
    column_mappings: Optional[dict] = None,
) -> dict[str, Any]:
    """Ingest all Excel files from a directory. Returns a summary dict."""
    src_path = Path(source_dir).expanduser()
    if not src_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    xlsx_files = sorted(src_path.glob("*.xlsx"))
    xls_files = sorted(src_path.glob("*.xls"))
    files = xlsx_files + xls_files

    if not files:
        print("No Excel files found.")
        return {"total": 0, "files": {}}

    print(f"Found {len(files)} Excel file(s) in {source_dir}")
    print("─" * 50)

    summary: dict[str, Any] = {"total": 0, "files": {}}

    for fpath in files:
        print(f"\n📄 {fpath.name}")
        try:
            count = ingest_single_file(fpath, embedder, db, column_mappings)
            summary["files"][fpath.name] = count
            summary["total"] += count
            print(f"  ✅ {count} parts indexed")
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            summary["files"][fpath.name] = 0

    print("─" * 50)
    print(f"Total: {summary['total']} parts indexed across {len(files)} file(s)")
    return summary


def get_ingestion_summary(db: VectorDB) -> dict:
    """Return a summary of what's currently in the vector store."""
    count = db.count()
    return {"total_parts": count}
