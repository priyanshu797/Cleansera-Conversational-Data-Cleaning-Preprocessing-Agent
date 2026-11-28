"""Business Report Engine.

Generates structured analytical reports from a pandas DataFrame and returns
them as downloadable files:

    build_excel_report(df, profile, session_meta) -> BytesIO (.xlsx)
    build_pdf_report(df, profile, session_meta)   -> BytesIO (.pdf)
    build_csv_report(df)                           -> BytesIO (.csv)

A report contains only sections supported by the available data:
    1. Dataset overview
    2. Data quality (missing values, duplicates, type issues)
    3. Statistical summary (numeric columns)
    4. Category analysis (top value-counts per categorical column)
    5. Business metrics (revenue, quantity, top performers) if present
    6. Cleaning log (operations applied this session)
    7. Key findings and recommendations
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_excel_report(df: pd.DataFrame,
                       profile: dict,
                       session_meta: dict | None = None) -> io.BytesIO:
    """Build a multi-sheet Excel report and return a BytesIO object."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        wb   = writer.book
        fmt  = _formats(wb)

        _xl_overview(writer, wb, fmt, df, profile, session_meta)
        _xl_quality(writer, wb, fmt, df, profile)
        _xl_stats(writer, wb, fmt, df, profile)
        _xl_categories(writer, wb, fmt, df, profile)
        _xl_business(writer, wb, fmt, df, profile)

    buf.seek(0)
    return buf


def build_csv_report(df: pd.DataFrame) -> io.BytesIO:
    """Return the current working DataFrame as a UTF-8 CSV."""
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    buf.seek(0)
    return buf


def build_pdf_report(df: pd.DataFrame,
                     profile: dict,
                     session_meta: dict | None = None) -> io.BytesIO:
    """Build a text-based PDF report and return a BytesIO object."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer,
            Table, TableStyle, HRFlowable,
        )
    except ImportError:
        raise RuntimeError("PDF generation requires reportlab: pip install reportlab")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
        leftMargin=1.8*cm, rightMargin=1.8*cm,
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"],
                         fontSize=18, spaceAfter=6, textColor=colors.black)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"],
                         fontSize=13, spaceBefore=12, spaceAfter=4,
                         textColor=colors.HexColor("#111111"))
    body = ParagraphStyle("Body", parent=styles["Normal"],
                           fontSize=9, leading=13)
    mono = ParagraphStyle("Mono", parent=styles["Code"],
                           fontSize=8, leading=11,
                           backColor=colors.HexColor("#f5f5f5"))

    story = []
    _p  = lambda txt, s=body:   story.append(Paragraph(txt, s))
    _sp = lambda h=0.3:         story.append(Spacer(1, h*cm))
    _hr = lambda:               story.append(HRFlowable(width="100%", thickness=0.5,
                                                        color=colors.HexColor("#cccccc")))

    # ── Title ──────────────────────────────────────────────────────────────
    fname = (session_meta or {}).get("filename", "Dataset")
    _p(f"Cleansera — Data Analysis Report", h1)
    _p(f"File: <b>{fname}</b> &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body)
    _hr(); _sp()

    # ── 1. Dataset overview ────────────────────────────────────────────────
    _p("1. Dataset Overview", h2)
    rows_n = profile.get("rows", len(df))
    cols_n = len(profile.get("columns", df.columns))
    _p(f"{rows_n:,} rows &nbsp;× &nbsp;{cols_n} columns", body)
    _p(f"Numeric columns: {', '.join(profile.get('numeric_columns', []))}", body)
    _p(f"Categorical columns: {', '.join(profile.get('categorical_columns', []))}", body)
    _p(f"Date columns: {', '.join(profile.get('datetime_columns', []))}", body)
    _sp()

    # ── 2. Data quality ────────────────────────────────────────────────────
    _p("2. Data Quality", h2)
    missing_total = sum(profile.get("missing_values", {}).values())
    dup_count     = int(df.duplicated().sum())
    q_data = [["Check", "Count", "Status"]]
    q_data.append(["Missing values", str(missing_total),
                   "⚠ Needs attention" if missing_total > 0 else "✓ OK"])
    q_data.append(["Duplicate rows",  str(dup_count),
                   "⚠ Needs attention" if dup_count > 0 else "✓ OK"])
    story.append(_pdf_table(q_data, col_widths=[9*cm, 3*cm, 5*cm]))
    _sp()

    if missing_total > 0:
        _p("Missing value breakdown:", body)
        mv_data = [["Column", "Missing", "% of rows"]]
        for col, cnt in profile.get("missing_values", {}).items():
            if cnt > 0:
                mv_data.append([col, str(cnt), f"{cnt/rows_n*100:.1f}%"])
        story.append(_pdf_table(mv_data, col_widths=[8*cm, 3*cm, 4*cm]))
        _sp()

    # ── 3. Statistical summary ─────────────────────────────────────────────
    num_cols = profile.get("numeric_columns", [])
    if num_cols:
        _p("3. Statistical Summary", h2)
        desc = df[num_cols].describe().round(2).reset_index()
        desc_data = [desc.columns.tolist()] + desc.values.tolist()
        col_w = [3.5*cm] + [2.8*cm] * (len(desc.columns) - 1)
        story.append(_pdf_table([[str(v) for v in row] for row in desc_data],
                                col_widths=col_w))
        _sp()

    # ── 4. Category analysis ───────────────────────────────────────────────
    cat_cols = profile.get("categorical_columns", [])
    if cat_cols:
        _p("4. Category Analysis (Top 5 per column)", h2)
        for col in cat_cols[:5]:
            try:
                vc = df[col].value_counts(dropna=True).head(5)
                _p(f"<b>{col}</b>", body)
                vc_data = [["Value", "Count", "% Share"]]
                for val, cnt in vc.items():
                    vc_data.append([str(val), str(cnt), f"{cnt/rows_n*100:.1f}%"])
                story.append(_pdf_table(vc_data, col_widths=[8*cm, 3*cm, 3.5*cm]))
                _sp(0.2)
            except Exception:
                pass
        _sp()

    # ── 5. Business metrics ────────────────────────────────────────────────
    biz = _business_metrics(df, profile)
    if biz:
        _p("5. Business Metrics", h2)
        for line in biz:
            _p(f"• {line}", body)
        _sp()

    # ── 6. Key findings ────────────────────────────────────────────────────
    _p("6. Key Findings & Recommendations", h2)
    findings = _key_findings(df, profile)
    for f in findings:
        _p(f"• {f}", body)

    doc.build(story)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Excel sheet builders
# ---------------------------------------------------------------------------

def _formats(wb):
    """Return a dict of xlsxwriter formats."""
    return {
        "title":   wb.add_format({"bold": True, "font_size": 14, "font_color": "#111111"}),
        "header":  wb.add_format({"bold": True, "bg_color": "#1a1a1a", "font_color": "#ffffff",
                                   "border": 1, "align": "center"}),
        "row_even":wb.add_format({"bg_color": "#f5f5f5", "border": 1}),
        "row_odd": wb.add_format({"bg_color": "#ffffff",  "border": 1}),
        "warn":    wb.add_format({"bg_color": "#fff3cd", "border": 1}),
        "good":    wb.add_format({"bg_color": "#d4edda", "border": 1}),
        "num":     wb.add_format({"num_format": "#,##0.00", "border": 1}),
        "pct":     wb.add_format({"num_format": "0.0%", "border": 1}),
        "label":   wb.add_format({"bold": True, "border": 1}),
    }


def _xl_write_table(ws, fmt, headers: list, rows: list, start_row=2):
    """Write a header row + data rows to a worksheet."""
    for c, h in enumerate(headers):
        ws.write(start_row - 1, c, h, fmt["header"])
    for r_idx, row in enumerate(rows):
        f = fmt["row_even"] if r_idx % 2 == 0 else fmt["row_odd"]
        for c_idx, val in enumerate(row):
            ws.write(start_row + r_idx, c_idx, val, f)


def _xl_overview(writer, wb, fmt, df, profile, meta):
    ws = wb.add_worksheet("Overview")
    rows_n = profile.get("rows", len(df))
    ws.write("A1", "Dataset Overview", fmt["title"])
    info = [
        ("Filename",           (meta or {}).get("filename", "—")),
        ("Sheet",              str((meta or {}).get("sheet_name", "—"))),
        ("Generated",          datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Total rows",         rows_n),
        ("Total columns",      len(profile.get("columns", []))),
        ("Numeric columns",    ", ".join(profile.get("numeric_columns", []))),
        ("Categorical columns","", ),
        ("",                   ", ".join(profile.get("categorical_columns", []))),
        ("Date columns",       ", ".join(profile.get("datetime_columns", []))),
        ("Total missing",      sum(profile.get("missing_values", {}).values())),
        ("Duplicate rows",     int(df.duplicated().sum())),
    ]
    for i, (k, v) in enumerate(info, start=2):
        ws.write(i, 0, k, fmt["label"])
        ws.write(i, 1, v)
    ws.set_column(0, 0, 25)
    ws.set_column(1, 1, 50)


def _xl_quality(writer, wb, fmt, df, profile):
    ws = wb.add_worksheet("Data Quality")
    ws.write("A1", "Data Quality Report", fmt["title"])
    headers = ["Column", "Data Type", "Missing Count", "Missing %",
               "Unique Values", "Sample Values"]
    rows_n = profile.get("rows", 1)
    rows = []
    for col in profile.get("columns", []):
        miss  = profile.get("missing_values", {}).get(col, 0)
        uniq  = profile.get("unique_values",  {}).get(col, 0)
        dtype = profile.get("dtypes", {}).get(col, "unknown")
        samp  = ", ".join(profile.get("sample_values", {}).get(col, [])[:3])
        rows.append([col, dtype, miss, f"{miss/rows_n*100:.1f}%", uniq, samp])
    _xl_write_table(ws, fmt, headers, rows, start_row=3)
    for c, w in zip(range(6), [20, 15, 14, 12, 14, 40]):
        ws.set_column(c, c, w)


def _xl_stats(writer, wb, fmt, df, profile):
    num_cols = profile.get("numeric_columns", [])
    if not num_cols:
        return
    ws   = wb.add_worksheet("Statistics")
    ws.write("A1", "Statistical Summary", fmt["title"])
    desc = df[num_cols].describe().round(4).reset_index()
    headers = desc.columns.tolist()
    rows    = desc.values.tolist()
    _xl_write_table(ws, fmt, headers, [[str(v) for v in r] for r in rows], start_row=3)
    ws.set_column(0, len(headers), 15)


def _xl_categories(writer, wb, fmt, df, profile):
    cat_cols = profile.get("categorical_columns", [])
    if not cat_cols:
        return
    ws = wb.add_worksheet("Category Analysis")
    ws.write("A1", "Top Value Counts per Categorical Column", fmt["title"])
    row_offset = 3
    for col in cat_cols[:8]:
        try:
            vc = df[col].value_counts(dropna=True).head(10)
            ws.write(row_offset - 1, 0, col, fmt["label"])
            ws.write(row_offset - 1, 1, "Count",   fmt["header"])
            ws.write(row_offset - 1, 2, "% Share", fmt["header"])
            for i, (val, cnt) in enumerate(vc.items()):
                f = fmt["row_even"] if i % 2 == 0 else fmt["row_odd"]
                ws.write(row_offset + i, 0, str(val), f)
                ws.write(row_offset + i, 1, int(cnt), f)
                ws.write(row_offset + i, 2, cnt / len(df), fmt["pct"])
            row_offset += len(vc) + 3
        except Exception:
            pass
    ws.set_column(0, 2, 20)


def _xl_business(writer, wb, fmt, df, profile):
    biz = _business_metrics(df, profile)
    if not biz:
        return
    ws = wb.add_worksheet("Business Metrics")
    ws.write("A1", "Business Metrics", fmt["title"])
    for i, line in enumerate(biz, start=2):
        ws.write(i, 0, line)
    ws.set_column(0, 0, 80)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _business_metrics(df: pd.DataFrame, profile: dict) -> list[str]:
    """Extract business-relevant metrics from the DataFrame."""
    metrics = []
    rows_n  = max(len(df), 1)

    # Revenue / total amount
    for col in profile.get("numeric_columns", []):
        lower = col.lower()
        if any(kw in lower for kw in ["revenue", "amount", "sales", "total", "price", "value"]):
            try:
                total = float(df[col].sum())
                avg   = float(df[col].mean())
                mx    = float(df[col].max())
                metrics.append(f"Total {col}: {total:,.2f}")
                metrics.append(f"Average {col}: {avg:,.2f}")
                metrics.append(f"Max {col}: {mx:,.2f}")
            except Exception:
                pass

    # Top performer per category × revenue
    cat_cols = profile.get("categorical_columns", [])
    num_cols = profile.get("numeric_columns", [])
    if cat_cols and num_cols:
        for rev_col in num_cols:
            if any(kw in rev_col.lower() for kw in ["amount", "revenue", "sales", "total"]):
                for cat in cat_cols[:2]:
                    try:
                        top = df.groupby(cat)[rev_col].sum().idxmax()
                        top_val = df.groupby(cat)[rev_col].sum().max()
                        metrics.append(f"Top {cat} by {rev_col}: {top} ({top_val:,.2f})")
                    except Exception:
                        pass
                break

    return metrics


def _key_findings(df: pd.DataFrame, profile: dict) -> list[str]:
    findings = []
    rows_n   = profile.get("rows", len(df))

    missing_total = sum(profile.get("missing_values", {}).values())
    dup_count     = int(df.duplicated().sum())

    if missing_total == 0 and dup_count == 0:
        findings.append("Dataset is clean — no missing values or duplicates detected.")
    if missing_total > 0:
        worst_col = max(profile.get("missing_values", {}), key=lambda k: profile["missing_values"][k])
        findings.append(
            f"{missing_total} missing values detected. Worst column: "
            f"'{worst_col}' ({profile['missing_values'][worst_col]} nulls, "
            f"{profile['missing_values'][worst_col]/rows_n*100:.1f}%)."
        )
    if dup_count > 0:
        findings.append(f"{dup_count} duplicate rows detected ({dup_count/rows_n*100:.1f}% of data).")

    num_cols = profile.get("numeric_columns", [])
    if len(num_cols) >= 2:
        try:
            corr = df[num_cols].corr()
            pairs = []
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    v = abs(corr.iloc[i, j])
                    if v > 0.7:
                        pairs.append((num_cols[i], num_cols[j], v))
            for a, b, v in pairs[:3]:
                findings.append(f"Strong correlation ({v:.2f}) between '{a}' and '{b}'.")
        except Exception:
            pass

    if not findings:
        findings.append("No critical issues detected. Consider running statistical analysis for deeper insights.")
    return findings


def _pdf_table(data: list, col_widths: list = None):
    """Create a formatted ReportLab Table."""
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib import colors

    tbl = Table(data, colWidths=col_widths, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#1a1a1a")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTSIZE",    (0, 0), (-1, 0),  9),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("FONTSIZE",    (0, 1), (-1, -1), 8),
        ("TOPPADDING",  (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
    ]))
    return tbl
