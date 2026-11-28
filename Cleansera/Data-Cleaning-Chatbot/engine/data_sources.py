"""Automated data sourcing — extended to support PDF and Word documents.

Loads data into a pandas DataFrame from a variety of sources:

* Local files (CSV / Excel / JSON / Parquet / XML / TSV / TXT / PDF / DOCX)
* Public URLs pointing at CSV / JSON / Excel
* REST API endpoints (with headers, params, auth, and a JSON path to the rows)
* MySQL databases (table name or raw SQL query)

Excel specifics
---------------
``load_from_file`` returns the **first sheet** by default.  Call
``get_excel_sheets(path)`` to list all sheet names and then
``load_excel_sheet(path, sheet_name)`` to load a specific sheet.

PDF / DOCX specifics
---------------------
Tabular data is extracted where possible.  When no tables are found,
paragraph text is returned as a single-column DataFrame.  The ``meta``
dict always contains ``"doc_type": "pdf"`` or ``"doc_type": "docx"``
so callers can distinguish document results from true tabular data.

Every loader returns ``(df, meta)`` where ``meta`` describes the source.
``auto_source`` dispatches based on a config dict produced by the API layer.
"""

import io
import os
import json
import warnings

import pandas as pd

try:
    import requests
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False


# ---------------------------------------------------------------------------
# File sourcing — main entry point
# ---------------------------------------------------------------------------

def load_from_file(file_path: str, sheet_name=None):
    """Load a DataFrame from a local file based on its extension.

    Parameters
    ----------
    file_path:  path to the file on disk
    sheet_name: for Excel files — sheet name or index (0-based).
                None loads the first sheet.

    Supported: .csv · .xlsx / .xls · .json · .parquet · .xml ·
               .tsv / .txt · .pdf · .docx
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    fname = os.path.basename(file_path)

    if ext == ".csv":
        df = _read_csv_robust(file_path)
        meta = {"source_type": "file", "filename": fname, "doc_type": "csv"}
    elif ext in (".xlsx", ".xls"):
        df, meta = _load_excel(file_path, sheet_name)
        meta["filename"] = fname
    elif ext == ".json":
        df = _json_to_df(file_path)
        meta = {"source_type": "file", "filename": fname, "doc_type": "json"}
    elif ext == ".parquet":
        df = pd.read_parquet(file_path)
        meta = {"source_type": "file", "filename": fname, "doc_type": "parquet"}
    elif ext == ".xml":
        df = _xml_to_df(file_path)
        meta = {"source_type": "file", "filename": fname, "doc_type": "xml"}
    elif ext in (".tsv", ".txt"):
        df = _read_csv_robust(file_path, sep="\t")
        meta = {"source_type": "file", "filename": fname, "doc_type": ext.lstrip(".")}
    elif ext == ".pdf":
        df, meta = _load_pdf(file_path)
        meta["filename"] = fname
    elif ext in (".docx", ".doc"):
        df, meta = _load_docx(file_path)
        meta["filename"] = fname
    else:
        # Last resort: try CSV then JSON.
        try:
            df = _read_csv_robust(file_path)
        except Exception:
            df = _json_to_df(file_path)
        meta = {"source_type": "file", "filename": fname, "doc_type": "unknown"}

    df = _coerce_datetimes(df)
    return df, meta


# ---------------------------------------------------------------------------
# Excel helpers — sheet listing + per-sheet loading
# ---------------------------------------------------------------------------

def get_excel_sheets(file_path: str) -> list:
    """Return a list of sheet names from an Excel workbook."""
    xl = pd.ExcelFile(file_path)
    return xl.sheet_names


def load_excel_sheet(file_path: str, sheet_name) -> tuple:
    """Load a specific sheet from an Excel file and return (df, meta)."""
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df = _coerce_datetimes(df)
    return df, {
        "source_type": "file",
        "filename": os.path.basename(file_path),
        "doc_type": "excel",
        "sheet_name": sheet_name,
        "all_sheets": get_excel_sheets(file_path),
    }


def _load_excel(file_path: str, sheet_name=None) -> tuple:
    """Internal Excel loader — returns (df, meta)."""
    all_sheets = get_excel_sheets(file_path)
    target_sheet = sheet_name if sheet_name is not None else all_sheets[0]
    df = pd.read_excel(file_path, sheet_name=target_sheet)
    return df, {
        "source_type": "file",
        "doc_type": "excel",
        "sheet_name": target_sheet,
        "all_sheets": all_sheets,
    }


# ---------------------------------------------------------------------------
# PDF loader
# ---------------------------------------------------------------------------

def _load_pdf(file_path: str) -> tuple:
    """Extract tables (or text) from a PDF file."""
    try:
        import pdfplumber
    except ImportError:
        raise RuntimeError(
            "PDF support requires pdfplumber. Run: pip install pdfplumber"
        )

    all_tables = []
    all_text_rows = []

    with pdfplumber.open(file_path) as pdf:
        total_pages = len(pdf.pages)
        for page in pdf.pages:
            # Try to extract structured tables first.
            tables = page.extract_tables()
            for tbl in tables:
                if tbl and len(tbl) > 1:
                    headers = [str(h or f"col_{i}") for i, h in enumerate(tbl[0])]
                    for row in tbl[1:]:
                        all_tables.append(dict(zip(headers, [str(c or "") for c in row])))
            # Also capture plain text as fallback.
            text = page.extract_text() or ""
            if text.strip():
                all_text_rows.append({"page": page.page_number, "text": text.strip()})

    if all_tables:
        df = pd.DataFrame(all_tables)
        # Try to coerce columns that look numeric.
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        content_type = "tables"
    elif all_text_rows:
        df = pd.DataFrame(all_text_rows)
        content_type = "text"
    else:
        df = pd.DataFrame({"content": ["No extractable content found in PDF."]})
        content_type = "empty"

    return df, {
        "source_type": "file",
        "doc_type": "pdf",
        "total_pages": total_pages,
        "content_type": content_type,
        "is_document": content_type != "tables",
        "note": (
            "PDF tables extracted." if content_type == "tables"
            else "No tables found — text extracted as plain rows."
        ),
    }


# ---------------------------------------------------------------------------
# Word (.docx) loader
# ---------------------------------------------------------------------------

def _load_docx(file_path: str) -> tuple:
    """Extract tables (or paragraphs) from a Word document."""
    try:
        from docx import Document as _Document
    except ImportError:
        raise RuntimeError(
            "Word support requires python-docx. Run: pip install python-docx"
        )

    doc = _Document(file_path)
    all_table_rows = []

    # Extract all tables in the document.
    for table in doc.tables:
        if not table.rows:
            continue
        headers = [cell.text.strip() or f"col_{j}"
                   for j, cell in enumerate(table.rows[0].cells)]
        for row in table.rows[1:]:
            cells = [cell.text.strip() for cell in row.cells]
            all_table_rows.append(dict(zip(headers, cells)))

    if all_table_rows:
        df = pd.DataFrame(all_table_rows)
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        content_type = "tables"
    else:
        # Fall back to paragraph text.
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        df = pd.DataFrame({"paragraph": paragraphs})
        content_type = "text"

    return df, {
        "source_type": "file",
        "doc_type": "docx",
        "content_type": content_type,
        "is_document": content_type != "tables",
        "note": (
            "Word tables extracted." if content_type == "tables"
            else "No tables found — paragraphs extracted as plain rows."
        ),
    }


# ---------------------------------------------------------------------------
# CSV / TSV robust reader
# ---------------------------------------------------------------------------

def _read_csv_robust(path, sep=None):
    """Read a CSV/TSV file, trying multiple encodings and separators."""
    encodings = ["utf-8-sig", "utf-8", "latin-1", "cp1252"]
    if sep is None:
        try:
            import csv as csv_mod
            with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
                sample = fh.read(4096)
            dialect = csv_mod.Sniffer().sniff(sample, delimiters=",;\t|")
            sep = dialect.delimiter
        except Exception:
            sep = ","

    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, sep=sep, on_bad_lines="skip")
        except (UnicodeDecodeError, Exception):
            continue
    return pd.read_csv(path, encoding="latin-1", sep=sep, on_bad_lines="skip")


# ---------------------------------------------------------------------------
# XML loader
# ---------------------------------------------------------------------------

def _xml_to_df(path):
    try:
        return pd.read_xml(path)
    except AttributeError:
        pass
    except Exception:
        pass

    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    root = tree.getroot()
    rows = []
    for child in root:
        row = child.attrib.copy()
        for sub in child:
            tag = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
            row[tag] = (sub.text or "").strip()
        rows.append(row)

    if not rows:
        for container in root:
            for item in container:
                row = item.attrib.copy()
                for sub in item:
                    tag = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
                    row[tag] = (sub.text or "").strip()
                rows.append(row)

    if not rows:
        raise ValueError("Could not extract tabular data from the XML file")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# JSON loader
# ---------------------------------------------------------------------------

def _json_to_df(path):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return _json_payload_to_df(payload)


def _json_payload_to_df(payload):
    if isinstance(payload, list):
        return pd.json_normalize(payload)
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, list):
                return pd.json_normalize(value)
        return pd.json_normalize([payload])
    raise ValueError("Unsupported JSON structure for tabular conversion")


# ---------------------------------------------------------------------------
# URL sourcing
# ---------------------------------------------------------------------------

def load_from_url(url):
    if not HAS_REQUESTS:
        raise RuntimeError("The 'requests' package is required to load data from a URL.")

    headers = {"User-Agent": "Cleansera/1.0"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()

    content = resp.content
    lower_url = url.lower().split("?")[0]
    content_type = resp.headers.get("Content-Type", "").lower()

    if lower_url.endswith(".csv") or "csv" in content_type:
        df = _read_csv_robust(io.StringIO(content.decode("utf-8-sig", errors="replace")))
    elif lower_url.endswith(".json") or "json" in content_type:
        df = _json_payload_to_df(resp.json())
    elif lower_url.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    elif lower_url.endswith(".xml") or "xml" in content_type:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            df = _xml_to_df(tmp_path)
        finally:
            os.unlink(tmp_path)
    else:
        try:
            df = _json_payload_to_df(resp.json())
        except Exception:
            df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")

    df = _coerce_datetimes(df)
    return df, {"source_type": "url", "url": url}


# ---------------------------------------------------------------------------
# REST API sourcing
# ---------------------------------------------------------------------------

def load_from_api(url, method="GET", headers=None, params=None, body=None,
                  data_path=None, auth=None, timeout=30):
    if not HAS_REQUESTS:
        raise RuntimeError("The 'requests' package is required to load data from an API.")

    method = (method or "GET").upper()
    resp = requests.request(
        method, url,
        headers=headers or {},
        params=params or {},
        json=body if method in ("POST", "PUT", "PATCH") else None,
        auth=auth,
        timeout=timeout,
    )
    resp.raise_for_status()

    try:
        payload = resp.json()
    except Exception as exc:
        raise RuntimeError(f"API response was not valid JSON: {exc}")

    if data_path:
        for key in data_path.split("."):
            if key.isdigit() and isinstance(payload, list):
                payload = payload[int(key)]
            elif isinstance(payload, dict):
                payload = payload.get(key)
            else:
                break

    if isinstance(payload, list):
        df = pd.json_normalize(payload)
    elif isinstance(payload, dict):
        df = _json_payload_to_df(payload)
    else:
        raise RuntimeError("API response did not contain a tabular structure.")

    df = _coerce_datetimes(df)
    return df, {
        "source_type": "api",
        "url": url,
        "method": method,
        "data_path": data_path,
    }


# ---------------------------------------------------------------------------
# MySQL sourcing
# ---------------------------------------------------------------------------

def load_from_mysql(host, port, user, password, database, table=None,
                    query=None, ssl_ca=None):
    try:
        from sqlalchemy import create_engine, text
    except Exception:
        raise RuntimeError(
            "MySQL support requires pymysql and sqlalchemy: pip install pymysql sqlalchemy"
        )

    if not table and not query:
        raise ValueError("Either 'table' or 'query' must be provided for MySQL sourcing.")

    port = int(port or 3306)
    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    connect_args = {"ssl_ca": ssl_ca} if ssl_ca else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    sql = query if query else f"SELECT * FROM `{table}`"
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)

    df = _coerce_datetimes(df)
    return df, {
        "source_type": "mysql",
        "host": host,
        "port": port,
        "database": database,
        "table": table,
        "query": query,
        "engine": engine,
        "connection_uri": f"mysql+pymysql://{user}:***@{host}:{port}/{database}",
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def auto_source(config):
    """Dispatch to the correct loader based on config['source']."""
    source = (config or {}).get("source", "file")
    if source == "file":
        return load_from_file(config["path"],
                              sheet_name=config.get("sheet_name"))
    if source == "url":
        return load_from_url(config["url"])
    if source == "api":
        return load_from_api(
            url=config["url"],
            method=config.get("method", "GET"),
            headers=config.get("headers"),
            params=config.get("params"),
            body=config.get("body"),
            data_path=config.get("data_path"),
            auth=config.get("auth"),
            timeout=config.get("timeout", 30),
        )
    if source == "mysql":
        return load_from_mysql(
            host=config["host"],
            port=config.get("port", 3306),
            user=config["user"],
            password=config["password"],
            database=config["database"],
            table=config.get("table"),
            query=config.get("query"),
            ssl_ca=config.get("ssl_ca"),
        )
    raise ValueError(f"Unknown data source: {source!r}")


# ---------------------------------------------------------------------------
# Datetime coercion helper
# ---------------------------------------------------------------------------

def _coerce_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Auto-detect and convert columns that look like dates."""
    import re
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().astype(str).head(10).tolist()
            if any(re.search(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}", s) for s in sample):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        converted = pd.to_datetime(df[col], errors="coerce")
                    if converted.notna().sum() >= len(df) * 0.5:
                        df[col] = converted
                except Exception:
                    pass
    return df


import io
import os
import json

import pandas as pd

# Optional dependencies are imported lazily so the engine still works when they
# are not installed (e.g. MySQL support is opt-in).
# (old duplicate block removed — all loaders are defined above)
