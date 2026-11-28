"""Reusable data-analysis functions.

Every public function follows the same contract:

    func(df: DataFrame, params: dict) -> dict

The returned dict always contains:

    success          bool
    result_type      "table" | "stats" | "message"
    data_changed     bool            (True when the working DataFrame changed)
    df               DataFrame       (new df when changed, else the input)
    summary          str             (human-readable description of what happened)
    meta             dict            (operation-specific metadata)
    suggested_charts list[dict]      (chart hints for the visualizer)

This makes the operation executor a trivial dispatcher and keeps every analysis
step reusable across manual calls, the chat pipeline, and future tests.
"""

import math
import re

import numpy as np
import pandas as pd

from .utils import json_safe


# ===========================================================================
# IDENTIFIER-COLUMN DETECTION  ← shared utility used by every chart hint
# ===========================================================================

# Keyword patterns that reliably flag an identifier / surrogate-key column.
# A column is considered an identifier when ALL of the following are true:
#   1. Its lowercased name ends with one of these suffixes OR equals a keyword.
#   2. All non-null values are unique  (uniqueness ratio ≥ 0.95).
# This keeps the check fast and avoids false positives on real metrics like
# "quantity" or "total_count".
_ID_SUFFIXES = (
    "_id", "_key", "_no", "_num", "_number", "_code", "_ref", "_uuid", "_guid",
    "_pk", "_sk",
)
_ID_EXACT = {
    "id", "key", "index", "row", "uuid", "guid", "sequence", "serial",
    "transactionid", "transaction_id", "orderid", "order_id",
    "customerid", "customer_id", "productid", "product_id",
    "userid", "user_id", "accountid", "account_id",
}


def is_identifier_column(col: str, series: pd.Series) -> bool:
    """Return True if *col* looks like an identifier / surrogate key.

    Criteria (all must hold):
    1. The column name (lower-cased, stripped) matches an ID pattern.
    2. The uniqueness ratio is ≥ 0.95 (nearly every value is unique).
    """
    name = col.lower().strip()

    # Rule 1 — name pattern
    name_looks_like_id = (
        name in _ID_EXACT
        or any(name.endswith(suf) for suf in _ID_SUFFIXES)
        or re.search(r'\bid\b', name) is not None   # standalone "id" token
    )
    if not name_looks_like_id:
        return False

    # Rule 2 — uniqueness (only meaningful if the column has values)
    n_total = len(series.dropna())
    if n_total == 0:
        return True   # empty column, treat as identifier
    uniqueness = series.nunique(dropna=True) / n_total
    return uniqueness >= 0.95


def analytic_numeric_columns(df: pd.DataFrame) -> list:
    """Return numeric columns that are analytically meaningful (not IDs)."""
    raw = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in raw if not is_identifier_column(c, df[c])]


def analytic_categorical_columns(df: pd.DataFrame) -> list:
    """Return categorical columns that are analytically meaningful (not IDs).

    Also excludes columns with extremely high cardinality (> 50 % unique),
    which are almost never useful in a bar / pie chart.
    Date columns stored as strings are also excluded so they don't appear
    as categorical chart axes.
    """
    _DATE_PATTERNS = re.compile(
        r'\b(date|time|timestamp|datetime|dt|month|year|week|day)\b',
        re.IGNORECASE,
    )
    raw = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    result = []
    n = max(len(df), 1)
    for c in raw:
        if is_identifier_column(c, df[c]):
            continue
        # Exclude datetime-looking string columns
        if _DATE_PATTERNS.search(c):
            continue
        # Also skip if the column's first non-null values look like dates
        sample = df[c].dropna().astype(str).head(5).tolist()
        if any(re.search(r'\d{1,4}[-/]\d{1,2}[-/]\d{1,4}', s) for s in sample):
            continue
        cardinality_ratio = df[c].nunique(dropna=True) / n
        if cardinality_ratio > 0.50:
            continue   # too many distinct values to chart usefully
        result.append(c)
    return result


def analytic_datetime_columns(df: pd.DataFrame) -> list:
    """Return datetime columns (IDs rarely have datetime dtype, but check anyway)."""
    raw = df.select_dtypes(include=["datetime64"]).columns.tolist()
    return [c for c in raw if not is_identifier_column(c, df[c])]


# ---------------------------------------------------------------------------
# Result helper
# ---------------------------------------------------------------------------

def _ok(**kwargs):
    base = {
        "success": True,
        "result_type": "message",
        "data_changed": False,
        "df": None,
        "summary": "",
        "meta": {},
        "suggested_charts": [],
    }
    base.update(kwargs)
    return base


def _err(message, **kwargs):
    base = {
        "success": False,
        "result_type": "message",
        "data_changed": False,
        "df": None,
        "summary": message,
        "meta": {},
        "suggested_charts": [],
    }
    base.update(kwargs)
    return base


def _require_columns(df, columns, op_name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        return f"{op_name}: column(s) not found: {', '.join(missing)}"
    return None


# ===========================================================================
# CLEANING OPERATIONS
# ===========================================================================

def clean_duplicates(df, params):
    """Remove duplicate rows."""
    subset = params.get("columns") or None
    keep = params.get("keep", "first")
    if keep not in ("first", "last", False):
        keep = "first"

    before = len(df)
    result = df.drop_duplicates(subset=subset, keep=keep)
    removed = before - len(result)

    return _ok(
        result_type="message",
        data_changed=removed > 0,
        df=result,
        summary=f"Removed {removed} duplicate row(s) "
                f"({'keeping ' + str(keep) if keep else 'dropping all duplicates'}).",
        meta={"removed": int(removed), "remaining": int(len(result))},
    )


def clean_missing(df, params):
    """Handle missing values via drop / fill / interpolate."""
    strategy = params.get("strategy", "drop")
    columns = params.get("columns") or df.columns.tolist()

    err = _require_columns(df, columns, "clean_missing")
    if err:
        return _err(err)

    before = int(df[columns].isna().sum().sum())
    target = df.copy()

    if strategy == "drop":
        target = target.dropna(subset=columns)
        summary = f"Dropped rows with missing values in {', '.join(columns)}."
    elif strategy == "fill":
        fill_value = params.get("fill_value")
        fill_method = params.get("fill_method")  # ffill / bfill
        if fill_method in ("ffill", "bfill"):
            # pandas 2.x removed fillna(method=); use the named methods instead.
            if fill_method == "ffill":
                target[columns] = target[columns].ffill()
            else:
                target[columns] = target[columns].bfill()
            summary = f"Filled missing values using {fill_method}."
        elif fill_method == "mean":
            for col in columns:
                if pd.api.types.is_numeric_dtype(target[col]):
                    target[col] = target[col].fillna(target[col].mean())
            summary = "Filled missing values with column mean."
        elif fill_method == "median":
            for col in columns:
                if pd.api.types.is_numeric_dtype(target[col]):
                    target[col] = target[col].fillna(target[col].median())
            summary = "Filled missing values with column median."
        elif fill_method == "mode":
            for col in columns:
                mode_val = target[col].mode(dropna=True)
                if len(mode_val) > 0:
                    target[col] = target[col].fillna(mode_val.iloc[0])
            summary = "Filled missing values with column mode."
        else:
            # Numeric columns get numeric fills; others get string fills.
            for col in columns:
                if pd.api.types.is_numeric_dtype(target[col]):
                    fill = 0 if fill_value is None else fill_value
                    try:
                        fill = float(fill)
                    except (TypeError, ValueError):
                        fill = 0
                else:
                    fill = "" if fill_value is None else str(fill_value)
                target[col] = target[col].fillna(fill)
            summary = f"Filled missing values in {', '.join(columns)}."
    elif strategy == "interpolate":
        for col in columns:
            if pd.api.types.is_numeric_dtype(target[col]):
                target[col] = target[col].interpolate()
        summary = f"Interpolated missing values in numeric columns: {', '.join(columns)}."
    else:
        return _err(f"Unknown missing-value strategy: {strategy!r}")

    after = int(target[columns].isna().sum().sum())
    return _ok(
        result_type="message",
        data_changed=before != after,
        df=target,
        summary=f"{summary} ({before} -> {after} missing cell(s)).",
        meta={"filled_or_dropped": before - after, "strategy": strategy},
    )


def clean_types(df, params):
    """Cast columns to specified types."""
    column_types = params.get("column_types", {})
    if not column_types:
        # Auto-detect: try numeric for object columns that look numeric.
        for col in df.columns:
            if df[col].dtype == object:
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().sum() >= len(df) * 0.8:
                    df = df.copy()
                    df[col] = converted
        return _ok(
            result_type="message",
            data_changed=True,
            df=df,
            summary="Auto-detected and converted numeric-looking columns.",
            meta={"auto": True},
        )

    target = df.copy()
    applied = []
    for col, dtype in column_types.items():
        if col not in target.columns:
            continue
        try:
            if dtype in ("int", "int64", "integer"):
                # Nullable Int64 so NaN (from coercion failures) is preserved.
                target[col] = pd.to_numeric(target[col], errors="coerce").astype("Int64")
            elif dtype in ("float", "float64"):
                # Force a float cast; to_numeric keeps all-int columns as int64.
                target[col] = pd.to_numeric(target[col], errors="coerce").astype(float)
            elif dtype in ("datetime", "date", "datetime64"):
                target[col] = pd.to_datetime(target[col], errors="coerce")
            elif dtype in ("str", "string", "object"):
                target[col] = target[col].astype(str)
            elif dtype == "category":
                target[col] = target[col].astype("category")
            applied.append(f"{col}->{dtype}")
        except Exception:
            pass

    return _ok(
        result_type="message",
        data_changed=bool(applied),
        df=target,
        summary=f"Converted data types: {', '.join(applied) or 'none applied'}.",
        meta={"applied": applied},
    )


def clean_whitespace(df, params):
    """Trim leading/trailing whitespace from string columns."""
    columns = params.get("columns") or df.select_dtypes(include=["object"]).columns.tolist()
    err = _require_columns(df, columns, "clean_whitespace")
    if err:
        return _err(err)

    target = df.copy()
    for col in columns:
        if target[col].dtype == object:
            target[col] = target[col].astype(str).str.strip()
    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Trimmed whitespace in {', '.join(columns)}.",
        meta={"columns": columns},
    )


def clean_case(df, params):
    """Standardise text case."""
    columns = params.get("columns") or df.select_dtypes(include=["object"]).columns.tolist()
    case = params.get("case", "lower")
    err = _require_columns(df, columns, "clean_case")
    if err:
        return _err(err)

    target = df.copy()
    for col in columns:
        if target[col].dtype == object:
            series = target[col].astype(str)
            if case == "lower":
                target[col] = series.str.lower()
            elif case == "upper":
                target[col] = series.str.upper()
            elif case == "title":
                target[col] = series.str.title()
            elif case == "capitalize":
                target[col] = series.str.capitalize()
    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Converted {', '.join(columns)} to {case} case.",
        meta={"case": case, "columns": columns},
    )


def clean_outliers(df, params):
    """Remove outliers from numeric columns via IQR or z-score."""
    columns = params.get("columns") or df.select_dtypes(include=[np.number]).columns.tolist()
    method = params.get("method", "iqr")
    threshold = params.get("threshold", 1.5 if method == "iqr" else 3)
    err = _require_columns(df, columns, "clean_outliers")
    if err:
        return _err(err)

    target = df.copy()
    mask = pd.Series([True] * len(target))
    for col in columns:
        if not pd.api.types.is_numeric_dtype(target[col]):
            continue
        s = target[col].dropna()
        if method == "iqr":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
            mask &= target[col].between(lower, upper) | target[col].isna()
        elif method == "zscore":
            std = s.std()
            if std and std > 0:
                z = (target[col] - s.mean()) / std
                mask &= z.abs().between(-threshold, threshold) | target[col].isna()

    before = len(target)
    target = target[mask]
    removed = before - len(target)
    return _ok(
        result_type="message",
        data_changed=removed > 0,
        df=target,
        summary=f"Removed {removed} outlier row(s) using {method} "
                f"(threshold={threshold}) on {', '.join(columns)}.",
        meta={"removed": int(removed), "method": method, "threshold": threshold},
    )


def clean_rename(df, params):
    """Rename columns. ``params['mapping']`` is {old: new}."""
    mapping = params.get("mapping", {})
    if not mapping:
        return _err("rename: no column mapping provided")
    target = df.rename(columns=mapping)
    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Renamed columns: {mapping}.",
        meta={"mapping": mapping},
    )


def clean_drop_columns(df, params):
    """Drop the listed columns."""
    columns = params.get("columns", [])
    if not columns:
        return _err("drop_columns: no columns specified")
    err = _require_columns(df, columns, "drop_columns")
    if err:
        return _err(err)
    target = df.drop(columns=columns)
    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Dropped columns: {', '.join(columns)}.",
        meta={"dropped": columns},
    )


# ===========================================================================
# FILTER / SORT OPERATIONS
# ===========================================================================

def filter_rows(df, params):
    """Filter rows by a list of conditions combined with AND/OR logic.

    Each condition: {"column": str, "op": str, "value": any}
    Supported ops: ==, !=, >, <, >=, <=, in, not_in, contains, startswith,
                   endswith, between, isnull, notnull
    """
    conditions = params.get("conditions", [])
    logic = params.get("logic", "and").lower()
    if not conditions:
        return _err("filter: no conditions provided")

    masks = []
    errors = []
    for cond in conditions:
        col = cond.get("column")
        op = cond.get("op", "==")
        val = cond.get("value")
        if col not in df.columns:
            errors.append(f"column '{col}' not found")
            continue
        series = df[col]
        try:
            if op == "==":
                m = series == val
            elif op == "!=":
                m = series != val
            elif op == ">":
                m = pd.to_numeric(series, errors="coerce") > float(val)
            elif op == "<":
                m = pd.to_numeric(series, errors="coerce") < float(val)
            elif op == ">=":
                m = pd.to_numeric(series, errors="coerce") >= float(val)
            elif op == "<=":
                m = pd.to_numeric(series, errors="coerce") <= float(val)
            elif op == "in":
                vals = val if isinstance(val, list) else [val]
                m = series.isin(vals)
            elif op == "not_in":
                vals = val if isinstance(val, list) else [val]
                m = ~series.isin(vals)
            elif op == "contains":
                m = series.astype(str).str.contains(str(val), case=False, na=False)
            elif op == "startswith":
                m = series.astype(str).str.startswith(str(val), na=False)
            elif op == "endswith":
                m = series.astype(str).str.endswith(str(val), na=False)
            elif op == "between":
                lo, hi = val[0], val[1]
                m = pd.to_numeric(series, errors="coerce").between(float(lo), float(hi))
            elif op == "isnull":
                m = series.isna()
            elif op == "notnull":
                m = series.notna()
            else:
                errors.append(f"unsupported op '{op}'")
                continue
            masks.append(m)
        except Exception as exc:
            errors.append(f"{col} {op} {val}: {exc}")

    if errors:
        return _err("filter: " + "; ".join(errors))
    if not masks:
        return _err("filter: no valid conditions")

    combined = masks[0]
    for m in masks[1:]:
        combined = combined & m if logic == "and" else combined | m

    result = df[combined]
    return _ok(
        result_type="table",
        data_changed=True,
        df=result,
        summary=f"Filtered rows ({logic.upper()}): {len(result)} of {len(df)} rows match.",
        meta={"matched": int(len(result)), "total": int(len(df)), "conditions": conditions},
        suggested_charts=[],
    )


def sort_rows(df, params):
    """Sort by one or more columns."""
    columns = params.get("columns") or ([params.get("column")] if params.get("column") else [])
    ascending = params.get("ascending", True)
    if not columns:
        return _err("sort: no columns specified")
    err = _require_columns(df, columns, "sort")
    if err:
        return _err(err)
    result = df.sort_values(by=columns, ascending=ascending).reset_index(drop=True)
    return _ok(
        result_type="table",
        data_changed=True,
        df=result,
        summary=f"Sorted by {', '.join(columns)} ({'ascending' if ascending else 'descending'}).",
        meta={"columns": columns, "ascending": ascending},
    )


# ===========================================================================
# AGGREGATION OPERATIONS
# ===========================================================================

def group_aggregate(df, params):
    """Group by columns and apply aggregations.

    params:
        group_by: list[str]
        aggregations: list[{column, func}]  func in
            count|sum|mean|median|min|max|std|var|first|last|nunique
    """
    group_by = params.get("group_by") or []
    aggregations = params.get("aggregations", [])
    if not group_by:
        return _err("aggregate: group_by columns required")
    if not aggregations:
        return _err("aggregate: at least one aggregation required")

    err = _require_columns(df, group_by, "aggregate")
    if err:
        return _err(err)

    agg_dict = {}
    for agg in aggregations:
        col = agg.get("column")
        func = agg.get("func", "sum")
        if col not in df.columns:
            return _err(f"aggregate: column '{col}' not found")
        valid_funcs = {"count", "sum", "mean", "median", "min", "max", "std",
                       "var", "first", "last", "nunique"}
        if func not in valid_funcs:
            return _err(f"aggregate: unsupported aggregation function '{func}'")
        agg_dict[col] = func

    try:
        result = df.groupby(group_by, dropna=False).agg(agg_dict).reset_index()
    except Exception as exc:
        return _err(f"aggregate failed: {exc}")

    # Flatten MultiIndex columns if produced.
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = ["_".join([str(c) for c in col if c]).strip("_")
                         for col in result.columns.values]

    # Suggest a bar chart of the first aggregation vs the group key.
    suggestions = []
    if len(result) > 0 and aggregations:
        agg_col = aggregations[0]["column"]
        suggestions.append({
            "chart_type": "bar",
            "x": group_by[0],
            "y": result.columns[-1],
            "title": f"{aggregations[0]['func'].capitalize()} of {agg_col} by {group_by[0]}",
        })

    return _ok(
        result_type="table",
        data_changed=False,
        df=df,
        summary=f"Aggregated {len(df)} rows into {len(result)} groups by {', '.join(group_by)}.",
        meta={"group_by": group_by, "aggregations": aggregations, "groups": int(len(result))},
        suggested_charts=suggestions,
        table_df=result,
    )


def pivot_table(df, params):
    """Create a pivot table."""
    index = params.get("index")
    columns = params.get("columns")
    values = params.get("values")
    aggfunc = params.get("aggfunc", "mean")
    if not (index and columns and values):
        return _err("pivot: index, columns and values are required")
    err = _require_columns(df, [index, columns, values], "pivot")
    if err:
        return _err(err)
    try:
        result = pd.pivot_table(df, index=index, columns=columns, values=values,
                                aggfunc=aggfunc, dropna=False).reset_index()
    except Exception as exc:
        return _err(f"pivot failed: {exc}")

    return _ok(
        result_type="table",
        data_changed=False,
        df=df,
        summary=f"Pivot table of {values} ({aggfunc}) with index={index}, columns={columns}.",
        meta={"index": index, "columns": columns, "values": values, "aggfunc": aggfunc},
        suggested_charts=[{
            "chart_type": "heatmap",
            "title": f"{aggfunc.capitalize()} of {values} by {index} / {columns}",
        }],
        table_df=result,
    )


# ===========================================================================
# STATISTICS OPERATIONS
# ===========================================================================

def stats_describe(df, params):
    """Return descriptive statistics for selected (or all analytic numeric) columns."""
    # Use only analytic (non-ID) numeric columns when no explicit list is given.
    columns = params.get("columns") or analytic_numeric_columns(df)
    if not columns:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    err = _require_columns(df, columns, "describe")
    if err:
        return _err(err)
    desc = df[columns].describe(include="all").T.reset_index()
    desc.rename(columns={"index": "column"}, inplace=True)
    stats = json_safe(desc.to_dict(orient="records"))

    return _ok(
        result_type="stats",
        data_changed=False,
        df=df,
        summary=f"Descriptive statistics for {', '.join(columns)}.",
        meta={"columns": columns},
        stats=stats,
        suggested_charts=[_describe_chart(columns)],
    )


def _describe_chart(columns):
    """Pick a renderable chart for a describe() result, skipping ID columns.

    ``columns`` is the explicit list passed to stats_describe — already
    filtered through analytic_numeric_columns when called from the default
    path, but could be user-supplied.  We pick the first non-ID column.
    """
    if not columns:
        return {}
    # Prefer the first column that is not an ID pattern (name-only check;
    # we don't have the full series here so just use the name heuristic).
    best = next(
        (c for c in columns if not any(c.lower().endswith(s) for s in _ID_SUFFIXES)
         and c.lower() not in _ID_EXACT),
        columns[0],
    )
    if len(columns) == 1:
        return {"chart_type": "box", "y": best, "title": f"Distribution of {best}"}
    return {"chart_type": "histogram", "x": best, "title": f"Distribution of {best}"}


def stats_correlation(df, params):
    """Compute a correlation matrix for numeric columns."""
    # Default to analytic (non-ID) numeric columns.
    columns = params.get("columns") or analytic_numeric_columns(df)
    if not columns:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    method = params.get("method", "pearson")
    if len(columns) < 2:
        return _err("correlation: need at least 2 numeric columns")
    err = _require_columns(df, columns, "correlation")
    if err:
        return _err(err)
    try:
        corr = df[columns].corr(method=method)
    except Exception as exc:
        return _err(f"correlation failed: {exc}")

    corr_records = json_safe(corr.reset_index().to_dict(orient="records"))
    matrix = json_safe(corr.values.tolist())
    labels = corr.columns.tolist()

    return _ok(
        result_type="stats",
        data_changed=False,
        df=df,
        summary=f"Correlation matrix ({method}) for {len(columns)} numeric columns.",
        meta={"method": method, "columns": columns},
        stats={"matrix": matrix, "labels": labels, "records": corr_records},
        suggested_charts=[{
            "chart_type": "heatmap",
            "title": f"{method.capitalize()} correlation matrix",
        }],
    )


def stats_value_counts(df, params):
    """Count unique values in a column."""
    column = params.get("column")
    top = int(params.get("top", 20))
    normalize = bool(params.get("normalize", False))
    if not column or column not in df.columns:
        return _err(f"value_counts: column '{column}' not found")
    vc = df[column].value_counts(normalize=normalize, dropna=False).head(top)
    result = pd.DataFrame({column: vc.index, ("percent" if normalize else "count"): vc.values})
    counts = json_safe(result.to_dict(orient="records"))

    return _ok(
        result_type="stats",
        data_changed=False,
        df=df,
        summary=f"Top {len(vc)} value counts for {column}.",
        meta={"column": column, "top": top},
        stats=counts,
        suggested_charts=[{
            "chart_type": "bar",
            "x": column,
            "y": "percent" if normalize else "count",
            "title": f"Top {len(vc)} values in {column}",
        }],
    )


def stats_summary(df, params):
    """One-shot analytical summary: shape, dtypes, missingness, numeric stats.

    Chart selection rules (applied in order, max 4 charts total):
    1. Revenue/amount numeric column  → histogram (distribution)
    2. Categorical × revenue          → bar chart  (aggregated)
    3. Date × revenue                 → line chart (trend)
    4. Second analytic numeric        → histogram  (distribution)
    5. Two analytic numerics          → scatter    (relationship)
    Never use identifier columns.
    """
    # Analytic column sets (ID columns excluded)
    an_num  = analytic_numeric_columns(df)        # e.g. Age, Quantity, Price, Total Amount
    an_cat  = analytic_categorical_columns(df)     # e.g. Gender, Product Category
    an_dt   = analytic_datetime_columns(df)        # e.g. Date

    # Full numeric list for the stats payload (includes IDs for completeness)
    all_num = df.select_dtypes(include=[np.number]).columns.tolist()

    summary = {
        "rows":                int(len(df)),
        "columns":             int(len(df.columns)),
        "numeric_columns":     all_num,
        "analytic_numeric":    an_num,
        "categorical_columns": [c for c in df.columns
                                 if c not in all_num
                                 and not pd.api.types.is_datetime64_any_dtype(df[c])],
        "missing_total":       int(df.isna().sum().sum()),
        "missing_by_column":   {c: int(df[c].isna().sum()) for c in df.columns},
        "duplicate_rows":      int(df.duplicated().sum()),
    }
    if an_num:
        summary["numeric_stats"] = json_safe(
            df[an_num].describe().T.reset_index().to_dict(orient="records")
        )

    # ── Smart chart selection ───────────────────────────────────────────────
    suggestions = []
    used_cols   = set()

    def _add(sug):
        """Add a suggestion only if all referenced columns exist in df."""
        for key in ("x", "y", "color"):
            col = sug.get(key)
            if col and col not in df.columns:
                return
        suggestions.append(sug)

    # Priority score for revenue-like columns — higher = more preferred.
    # We pick the column with the HIGHEST score, not just the first match.
    _REV_SCORE = {
        "revenue": 10, "total": 9, "amount": 9, "sales": 8,
        "income": 7, "profit": 7, "spend": 6, "value": 5,
        "price": 4, "cost": 3,
    }

    def _rev_score(col):
        lower = col.lower()
        return max((_REV_SCORE.get(kw, 0) for kw in _REV_SCORE if kw in lower),
                   default=0)

    rev_col = None
    best_score = 0
    for c in an_num:
        s = _rev_score(c)
        if s > best_score:
            best_score, rev_col = s, c
    if rev_col is None and an_num:
        rev_col = an_num[0]  # fall back to first analytic numeric

    if rev_col:
        _add({"chart_type": "histogram", "x": rev_col,
              "title": f"Distribution of {rev_col}"})
        used_cols.add(rev_col)

    # 2. Categorical × revenue → bar chart (top-level business view)
    if an_cat and rev_col:
        _add({"chart_type": "bar", "x": an_cat[0], "y": rev_col,
              "title": f"{rev_col} by {an_cat[0]}"})
        used_cols.add(an_cat[0])

    # 3. Date × revenue → line chart (trend)
    if an_dt and rev_col and len(suggestions) < 4:
        _add({"chart_type": "line", "x": an_dt[0], "y": rev_col,
              "title": f"{rev_col} over {an_dt[0]}"})
        used_cols.add(an_dt[0])

    # 4. Second distinct analytic numeric → histogram
    for c in an_num:
        if c not in used_cols and len(suggestions) < 4:
            _add({"chart_type": "histogram", "x": c,
                  "title": f"Distribution of {c}"})
            used_cols.add(c)
            break

    # 5. Two analytic numerics → scatter (only if we still have room)
    remaining = [c for c in an_num if c not in used_cols]
    if rev_col and remaining and len(suggestions) < 4:
        _add({"chart_type": "scatter", "x": rev_col, "y": remaining[0],
              "title": f"{remaining[0]} vs {rev_col}"})

    return _ok(
        result_type="stats",
        data_changed=False,
        df=df,
        summary=(
            f"Analytical summary of {len(df)} rows × {len(df.columns)} columns. "
            f"{len(an_num)} analytic numeric column(s), "
            f"{len(an_cat)} categorical column(s)."
        ),
        meta={"columns": params.get("columns") or df.columns.tolist()},
        stats=summary,
        suggested_charts=suggestions,
    )


# ===========================================================================
# TRANSFORM OPERATIONS  — value replacement, computed columns, date format,
#                         string ops, arithmetic
# ===========================================================================

def transform_replace(df, params):
    """Replace specific values in one or more columns.

    params:
        column:   str              — target column
        mapping:  {old: new, ...}  — explicit replace map  (use with column)
        columns:  [str, ...]       — apply the same mapping to multiple columns
        old:      any              — single old value
        new:      any              — single new value
        regex:    bool             — treat 'old' as a regex pattern

    Examples (all three styles are accepted):
        {"column": "Gender", "mapping": {"Male": "M", "Female": "F"}}
        {"column": "Status", "old": "pending", "new": "active"}
        {"column": "Notes",  "old": "N/A",     "new": null}
    """
    columns = params.get("columns") or (
        [params["column"]] if params.get("column") else []
    )
    if not columns:
        return _err("transform_replace: 'column' or 'columns' is required")

    err = _require_columns(df, columns, "transform_replace")
    if err:
        return _err(err)

    # Build a replace mapping from either 'mapping' dict or 'old'/'new' pair.
    mapping = params.get("mapping")
    if not mapping:
        old = params.get("old")
        new = params.get("new")
        if old is None:
            return _err("transform_replace: provide 'mapping' or 'old'+'new'")
        mapping = {old: new}

    use_regex = bool(params.get("regex", False))
    target = df.copy()
    replaced_counts = {}
    for col in columns:
        before = target[col].copy()
        try:
            if use_regex:
                for pat, rep in mapping.items():
                    target[col] = target[col].astype(str).str.replace(
                        str(pat), str(rep) if rep is not None else "", regex=True
                    )
            else:
                target[col] = target[col].replace(mapping)
        except Exception as exc:
            return _err(f"transform_replace on '{col}' failed: {exc}")
        changed = int((before != target[col]).sum())
        replaced_counts[col] = changed

    total = sum(replaced_counts.values())
    details = ", ".join(f"{c}: {n}" for c, n in replaced_counts.items())
    return _ok(
        result_type="message",
        data_changed=total > 0,
        df=target,
        summary=f"Replaced values — {total} cell(s) changed. ({details})",
        meta={"mapping": {str(k): str(v) for k, v in mapping.items()},
              "replaced_counts": replaced_counts},
    )


def transform_add_column(df, params):
    """Add a new column derived from existing columns.

    params:
        name:        str   — name of the new column
        expression:  str   — pandas eval expression  e.g. "Quantity * `Price per Unit`"
        fill_value:  any   — static value for all rows (alternative to expression)
        source:      str   — copy from this existing column (rename variant)
        dtype:       str   — optional cast after creation

    Security: expression is evaluated with pandas.eval in a no-builtins
    environment.  Only column references and arithmetic operators are allowed.
    """
    name = params.get("name")
    if not name:
        return _err("transform_add_column: 'name' (new column name) is required")

    target = df.copy()

    expression = params.get("expression")
    fill_value  = params.get("fill_value")
    source      = params.get("source")

    try:
        if expression:
            # Safe eval: only the DataFrame columns are in scope.
            target[name] = target.eval(expression, local_dict={})
            method = f"expression: {expression}"
        elif source is not None:
            if source not in df.columns:
                return _err(f"transform_add_column: source column '{source}' not found")
            target[name] = target[source]
            method = f"copy of '{source}'"
        elif fill_value is not None:
            target[name] = fill_value
            method = f"constant value: {fill_value!r}"
        else:
            return _err("transform_add_column: provide 'expression', 'fill_value', or 'source'")
    except Exception as exc:
        return _err(f"transform_add_column failed: {exc}")

    # Optional dtype cast
    dtype = params.get("dtype")
    if dtype:
        try:
            if dtype in ("int", "int64", "integer"):
                target[name] = pd.to_numeric(target[name], errors="coerce").astype("Int64")
            elif dtype in ("float", "float64"):
                target[name] = pd.to_numeric(target[name], errors="coerce").astype(float)
            elif dtype in ("str", "string"):
                target[name] = target[name].astype(str)
        except Exception:
            pass

    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Added column '{name}' ({method}).",
        meta={"new_column": name, "method": method},
    )


def transform_string(df, params):
    """Apply string operations to one or more text columns.

    params:
        columns:    [str]   — target columns
        operation:  str     — strip | lower | upper | title | capitalize |
                               replace | extract | split | pad | slice | zfill
        pattern:    str     — regex pattern for extract/replace/split
        replacement:str     — replacement string for replace
        part:       int     — which split part to keep (0-based, default 0)
        width:      int     — target width for pad/zfill
        fillchar:   str     — fill character for pad (default " ")
        side:       str     — left|right|both for pad
        start:      int     — start index for slice
        end:        int     — end index for slice
    """
    columns = params.get("columns") or ([params["column"]] if params.get("column") else [])
    if not columns:
        return _err("transform_string: 'columns' is required")
    err = _require_columns(df, columns, "transform_string")
    if err:
        return _err(err)

    op      = (params.get("operation") or "strip").lower()
    target  = df.copy()
    applied = []

    for col in columns:
        s = target[col].astype(str)
        try:
            if op == "strip":
                target[col] = s.str.strip()
            elif op == "lower":
                target[col] = s.str.lower()
            elif op == "upper":
                target[col] = s.str.upper()
            elif op == "title":
                target[col] = s.str.title()
            elif op == "capitalize":
                target[col] = s.str.capitalize()
            elif op == "replace":
                pat = params.get("pattern", "")
                rep = params.get("replacement", "")
                target[col] = s.str.replace(pat, rep, regex=True)
            elif op == "extract":
                pat  = params.get("pattern", "")
                part = int(params.get("part", 0))
                extracted = s.str.extract(f"({pat})", expand=False)
                target[col] = extracted
            elif op == "split":
                pat  = params.get("pattern", r"\s+")
                part = int(params.get("part", 0))
                target[col] = s.str.split(pat, expand=False).str[part]
            elif op == "pad":
                width    = int(params.get("width", 10))
                fillchar = str(params.get("fillchar", " "))
                side     = params.get("side", "right")
                target[col] = s.str.pad(width, side=side, fillchar=fillchar)
            elif op == "zfill":
                width = int(params.get("width", 5))
                target[col] = s.str.zfill(width)
            elif op == "slice":
                start = params.get("start")
                end   = params.get("end")
                target[col] = s.str[start:end]
            else:
                return _err(f"transform_string: unknown operation '{op}'")
            applied.append(col)
        except Exception as exc:
            return _err(f"transform_string '{op}' on '{col}' failed: {exc}")

    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Applied '{op}' to: {', '.join(applied)}.",
        meta={"operation": op, "columns": applied},
    )


def transform_date_format(df, params):
    """Parse and reformat date columns.

    params:
        columns:      [str]   — target column(s)
        input_format: str     — strptime format of the existing dates
                                (None = auto-detect with pd.to_datetime)
        output_format:str     — strftime format for the output  e.g. '%Y-%m-%d'
                                (None = leave as datetime dtype)
        to_datetime:  bool    — if True, convert to proper datetime dtype
                                (output_format is then ignored)
    """
    columns = params.get("columns") or ([params["column"]] if params.get("column") else [])
    if not columns:
        return _err("transform_date_format: 'columns' is required")
    err = _require_columns(df, columns, "transform_date_format")
    if err:
        return _err(err)

    input_fmt   = params.get("input_format")
    output_fmt  = params.get("output_format")
    to_datetime = bool(params.get("to_datetime", False))

    target  = df.copy()
    applied = []

    for col in columns:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if input_fmt:
                    dt = pd.to_datetime(target[col], format=input_fmt, errors="coerce")
                else:
                    dt = pd.to_datetime(target[col], errors="coerce")

            if to_datetime or not output_fmt:
                target[col] = dt
            else:
                target[col] = dt.dt.strftime(output_fmt)
            applied.append(col)
        except Exception as exc:
            return _err(f"transform_date_format on '{col}' failed: {exc}")

    out_desc = output_fmt or ("datetime" if to_datetime else "datetime")
    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Reformatted date column(s) {', '.join(applied)} → {out_desc}.",
        meta={"output_format": output_fmt, "columns": applied},
    )


def transform_math(df, params):
    """Apply a mathematical operation to one or more numeric columns.

    params:
        columns:   [str]   — target column(s)
        operation: str     — add | subtract | multiply | divide | power |
                              log | sqrt | abs | round | clip | normalize |
                              standardize
        value:     number  — operand for binary ops (add/subtract/multiply/divide/power)
        decimals:  int     — decimal places for round (default 2)
        lower:     number  — lower clip bound
        upper:     number  — upper clip bound
    """
    columns = params.get("columns") or ([params["column"]] if params.get("column") else [])
    if not columns:
        return _err("transform_math: 'columns' is required")
    err = _require_columns(df, columns, "transform_math")
    if err:
        return _err(err)

    op      = (params.get("operation") or "").lower()
    value   = params.get("value")
    target  = df.copy()
    applied = []

    for col in columns:
        if not pd.api.types.is_numeric_dtype(target[col]):
            return _err(f"transform_math: column '{col}' is not numeric")
        s = pd.to_numeric(target[col], errors="coerce")
        try:
            if op == "add":
                target[col] = s + float(value)
            elif op == "subtract":
                target[col] = s - float(value)
            elif op == "multiply":
                target[col] = s * float(value)
            elif op == "divide":
                if float(value) == 0:
                    return _err("transform_math: division by zero")
                target[col] = s / float(value)
            elif op == "power":
                target[col] = s ** float(value)
            elif op == "log":
                target[col] = np.log(s.clip(lower=1e-9))
            elif op == "sqrt":
                target[col] = np.sqrt(s.clip(lower=0))
            elif op == "abs":
                target[col] = s.abs()
            elif op == "round":
                decimals = int(params.get("decimals", 2))
                target[col] = s.round(decimals)
            elif op == "clip":
                lower = params.get("lower")
                upper = params.get("upper")
                target[col] = s.clip(lower=lower, upper=upper)
            elif op == "normalize":
                mn, mx = s.min(), s.max()
                target[col] = (s - mn) / (mx - mn) if mx != mn else s * 0
            elif op == "standardize":
                mn, std = s.mean(), s.std()
                target[col] = (s - mn) / std if std != 0 else s * 0
            else:
                return _err(f"transform_math: unknown operation '{op}'")
            applied.append(col)
        except Exception as exc:
            return _err(f"transform_math '{op}' on '{col}' failed: {exc}")

    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=f"Applied '{op}' to: {', '.join(applied)}.",
        meta={"operation": op, "columns": applied},
    )


# ===========================================================================
# EXCEL-EQUIVALENT FORMULA OPERATIONS
# Every function mirrors an Excel capability the user expects.
# ===========================================================================

def excel_formula(df, params):
    """SUM / AVERAGE / COUNT / MIN / MAX / MEDIAN / STD on a column,
    optionally scoped to a filter condition  (like SUMIF / AVERAGEIF).

    params:
        func:       "sum" | "average" | "count" | "min" | "max" |
                    "median" | "std" | "var" | "product"
        column:     str           — column to aggregate
        result_col: str | None    — if set, write per-row running result into new column
        condition_col: str | None — filter column (like SUMIF / COUNTIF range)
        condition_op:  str        — "==" | "!=" | ">" | "<" | ">=" | "<=" | "contains"
        condition_val: any        — filter value

    Returns a scalar summary in the stats payload.
    When result_col is provided it also writes to the DataFrame (data_changed=True).
    """
    func_name = (params.get("func") or "sum").lower()
    column    = params.get("column")
    if not column or column not in df.columns:
        return _err(f"excel_formula: column '{column}' not found")

    result_col    = params.get("result_col")
    cond_col      = params.get("condition_col")
    cond_op       = params.get("condition_op", "==")
    cond_val      = params.get("condition_val")

    target = df.copy()

    # Apply row filter (SUMIF / COUNTIF logic)
    mask = pd.Series([True] * len(target))
    if cond_col and cond_col in target.columns and cond_val is not None:
        s = target[cond_col]
        if cond_op == "==":        mask = s == cond_val
        elif cond_op == "!=":      mask = s != cond_val
        elif cond_op == ">":       mask = pd.to_numeric(s, errors="coerce") > float(cond_val)
        elif cond_op == "<":       mask = pd.to_numeric(s, errors="coerce") < float(cond_val)
        elif cond_op == ">=":      mask = pd.to_numeric(s, errors="coerce") >= float(cond_val)
        elif cond_op == "<=":      mask = pd.to_numeric(s, errors="coerce") <= float(cond_val)
        elif cond_op == "contains":mask = s.astype(str).str.contains(str(cond_val), case=False, na=False)

    series = pd.to_numeric(target.loc[mask, column], errors="coerce").dropna()

    _FUNCS = {
        "sum":     series.sum,
        "average": series.mean,
        "mean":    series.mean,
        "count":   lambda: series.count(),
        "counta":  lambda: series.count(),
        "min":     series.min,
        "max":     series.max,
        "median":  series.median,
        "std":     series.std,
        "var":     series.var,
        "product": series.prod,
    }
    if func_name not in _FUNCS:
        return _err(f"excel_formula: unsupported function '{func_name}'. "
                    f"Use: {', '.join(_FUNCS)}")

    result_val = float(_FUNCS[func_name]())

    # Optionally write result to a new column
    if result_col:
        target[result_col] = result_val

    cond_desc = ""
    if cond_col:
        cond_desc = f" where {cond_col} {cond_op} {cond_val!r}"

    return _ok(
        result_type="stats",
        data_changed=bool(result_col),
        df=target if result_col else df,
        summary=f"{func_name.upper()}({column}){cond_desc} = {result_val:,.4g}",
        meta={"func": func_name, "column": column, "result": result_val},
        stats={"formula": func_name.upper(), "column": column,
               "result": result_val, "rows_used": int(series.count()),
               "condition": cond_desc or "none"},
    )


def excel_lookup(df, params):
    """VLOOKUP / XLOOKUP — find a value in one column, return a value from another.

    params:
        lookup_value:  any   — value to search for
        lookup_col:    str   — column to search in  (like VLOOKUP lookup_col)
        return_col:    str   — column whose value to return
        result_col:    str   — write matched values into this new column (optional)
        exact:         bool  — exact match only (default True; False = nearest numeric)
        if_not_found:  any   — value when no match (default NaN)

    Example: "VLOOKUP CUST001 in Customer ID, return Total Amount"
    """
    lookup_value  = params.get("lookup_value")
    lookup_col    = params.get("lookup_col")
    return_col    = params.get("return_col")
    result_col    = params.get("result_col") or f"LOOKUP_{return_col}"
    exact         = bool(params.get("exact", True))
    not_found_val = params.get("if_not_found")

    if not lookup_col or lookup_col not in df.columns:
        return _err(f"excel_lookup: lookup_col '{lookup_col}' not found")
    if not return_col or return_col not in df.columns:
        return _err(f"excel_lookup: return_col '{return_col}' not found")

    target = df.copy()

    if exact:
        matched = target.loc[target[lookup_col] == lookup_value, return_col]
    else:
        # Nearest numeric match
        numeric_col = pd.to_numeric(target[lookup_col], errors="coerce")
        try:
            idx = (numeric_col - float(lookup_value)).abs().idxmin()
            matched = target.loc[[idx], return_col]
        except Exception:
            matched = pd.Series([], dtype=object)

    if len(matched) == 0:
        result_value = not_found_val
        summary = (f"LOOKUP '{lookup_value}' in '{lookup_col}' → not found "
                   f"(returned {not_found_val!r})")
    else:
        result_value = matched.iloc[0]
        summary = (f"LOOKUP '{lookup_value}' in '{lookup_col}' → "
                   f"'{return_col}' = {result_value!r} "
                   f"({len(matched)} match(es))")

    # Write result column = lookup_value → result for all matching rows
    target[result_col] = target[lookup_col].apply(
        lambda v: (target.loc[target[lookup_col] == v, return_col].iloc[0]
                   if (target[lookup_col] == v).any() else not_found_val)
    )

    return _ok(
        result_type="stats",
        data_changed=True,
        df=target,
        summary=summary,
        meta={"lookup_value": str(lookup_value), "result_col": result_col},
        stats={"lookup_value": str(lookup_value), "result_value": str(result_value),
               "matches": int(len(matched))},
    )


def excel_conditional(df, params):
    """IF / IFS — add a column whose value depends on a condition.

    params:
        condition_col: str           — column to test
        condition_op:  str           — "==" | "!=" | ">" | "<" | ">=" | "<=" |
                                       "contains" | "isnull" | "notnull" | "between"
        condition_val: any           — comparison value  (or [lo, hi] for between)
        true_value:    any           — value when condition is True
        false_value:   any           — value when condition is False
        result_col:    str           — name of the new column to create
        highlight:     bool          — if True, add a "Flag" column too (like conditional formatting)

    Excel equivalent: =IF(condition_col op condition_val, true_value, false_value)
    """
    cond_col    = params.get("condition_col")
    cond_op     = (params.get("condition_op") or "==").lower()
    cond_val    = params.get("condition_val")
    true_val    = params.get("true_value",  "Yes")
    false_val   = params.get("false_value", "No")
    result_col  = params.get("result_col")  or f"IF_{cond_col}"

    if not cond_col or cond_col not in df.columns:
        return _err(f"excel_conditional: condition_col '{cond_col}' not found")

    target = df.copy()
    s      = target[cond_col]
    num_s  = pd.to_numeric(s, errors="coerce")

    if cond_op == "==":        mask = s == cond_val
    elif cond_op == "!=":      mask = s != cond_val
    elif cond_op == ">":       mask = num_s > float(cond_val)
    elif cond_op == "<":       mask = num_s < float(cond_val)
    elif cond_op == ">=":      mask = num_s >= float(cond_val)
    elif cond_op == "<=":      mask = num_s <= float(cond_val)
    elif cond_op == "contains":mask = s.astype(str).str.contains(str(cond_val), case=False, na=False)
    elif cond_op == "isnull":  mask = s.isna()
    elif cond_op == "notnull": mask = s.notna()
    elif cond_op == "between":
        lo, hi = float(cond_val[0]), float(cond_val[1])
        mask = num_s.between(lo, hi)
    else:
        return _err(f"excel_conditional: unsupported op '{cond_op}'")

    target[result_col] = np.where(mask, true_val, false_val)

    true_count  = int(mask.sum())
    false_count = len(target) - true_count

    return _ok(
        result_type="message",
        data_changed=True,
        df=target,
        summary=(f"IF({cond_col} {cond_op} {cond_val!r}, {true_val!r}, {false_val!r}) "
                 f"→ column '{result_col}' added. "
                 f"{true_count} rows = {true_val!r}, {false_count} rows = {false_val!r}."),
        meta={"result_col": result_col, "true_count": true_count, "false_count": false_count},
    )


def excel_text(df, params):
    """Excel text functions: LEN, LEFT, RIGHT, MID, TRIM, UPPER, LOWER,
    PROPER, CONCAT, FIND, SUBSTITUTE, TEXT (number format).

    params:
        func:       "len"|"left"|"right"|"mid"|"trim"|"upper"|"lower"|
                    "proper"|"concat"|"find"|"substitute"|"text"
        column:     str            — source column
        result_col: str            — name of output column (default = func_COLUMN)
        n:          int            — chars for LEFT/RIGHT/MID
        start:      int            — start position for MID (1-based)
        find_text:  str            — text to find / substitute
        replace_text:str           — replacement for SUBSTITUTE
        columns:    list[str]      — columns to join for CONCAT
        sep:        str            — separator for CONCAT (default " ")
        format_str: str            — number/date format for TEXT
    """
    func_name  = (params.get("func") or "len").lower()
    column     = params.get("column")
    result_col = params.get("result_col") or f"{func_name.upper()}_{column or 'col'}"
    target     = df.copy()

    if func_name == "concat":
        cols = params.get("columns") or ([column] if column else [])
        sep  = params.get("sep", " ")
        err  = _require_columns(df, cols, "excel_text concat")
        if err:
            return _err(err)
        target[result_col] = target[cols].astype(str).agg(sep.join, axis=1)
        return _ok(result_type="message", data_changed=True, df=target,
                   summary=f"CONCAT({', '.join(cols)}) → '{result_col}'.",
                   meta={"result_col": result_col})

    if not column or column not in df.columns:
        return _err(f"excel_text: column '{column}' not found")

    s = target[column].astype(str)

    try:
        if func_name == "len":
            target[result_col] = s.str.len()
        elif func_name == "left":
            target[result_col] = s.str[:int(params.get("n", 1))]
        elif func_name == "right":
            n = int(params.get("n", 1))
            target[result_col] = s.str[-n:]
        elif func_name == "mid":
            start = int(params.get("start", 1)) - 1   # Excel is 1-based
            n     = int(params.get("n", 1))
            target[result_col] = s.str[start:start + n]
        elif func_name == "trim":
            target[result_col] = s.str.strip()
        elif func_name == "upper":
            target[result_col] = s.str.upper()
        elif func_name == "lower":
            target[result_col] = s.str.lower()
        elif func_name == "proper":
            target[result_col] = s.str.title()
        elif func_name == "find":
            find_text = str(params.get("find_text", ""))
            target[result_col] = s.str.find(find_text) + 1   # Excel is 1-based
        elif func_name == "substitute":
            find_text    = str(params.get("find_text", ""))
            replace_text = str(params.get("replace_text", ""))
            target[result_col] = s.str.replace(find_text, replace_text, regex=False)
        elif func_name == "text":
            fmt = params.get("format_str", "{:.2f}")
            # Try numeric format first, then datetime
            numeric = pd.to_numeric(target[column], errors="coerce")
            if numeric.notna().sum() > len(df) * 0.5:
                target[result_col] = numeric.apply(
                    lambda v: fmt.format(v) if pd.notna(v) else "")
            else:
                dt = pd.to_datetime(target[column], errors="coerce")
                target[result_col] = dt.dt.strftime(fmt)
        else:
            return _err(f"excel_text: unknown function '{func_name}'")
    except Exception as exc:
        return _err(f"excel_text '{func_name}' failed: {exc}")

    return _ok(result_type="message", data_changed=True, df=target,
               summary=f"{func_name.upper()}({column}) → column '{result_col}' added.",
               meta={"func": func_name, "column": column, "result_col": result_col})


def excel_date(df, params):
    """Excel date functions: YEAR, MONTH, DAY, WEEKDAY, WEEKNUM, HOUR, MINUTE,
    SECOND, DATE (construct), DATEDIF, DAYS, EDATE, TODAY (add constant),
    NETWORKDAYS (business days between two dates).

    params:
        func:       "year"|"month"|"day"|"weekday"|"weeknum"|"hour"|
                    "minute"|"second"|"datedif"|"days"|"edate"|
                    "networkdays"|"quarter"
        column:     str           — source date column
        end_column: str           — end date column (for datedif / days / networkdays)
        result_col: str           — output column name
        unit:       str           — "D"|"M"|"Y" for DATEDIF
        months:     int           — months to add for EDATE
    """
    func_name  = (params.get("func") or "year").lower()
    column     = params.get("column")
    result_col = params.get("result_col") or f"{func_name.upper()}_{column or 'col'}"

    if not column or column not in df.columns:
        return _err(f"excel_date: column '{column}' not found")

    target = df.copy()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(target[column], errors="coerce")

    try:
        if func_name == "year":
            target[result_col] = dt.dt.year
        elif func_name == "month":
            target[result_col] = dt.dt.month
        elif func_name == "day":
            target[result_col] = dt.dt.day
        elif func_name == "quarter":
            target[result_col] = dt.dt.quarter
        elif func_name == "weekday":
            target[result_col] = dt.dt.dayofweek + 1   # Excel: Mon=1
        elif func_name == "weeknum":
            target[result_col] = dt.dt.isocalendar().week.astype(int)
        elif func_name == "hour":
            target[result_col] = dt.dt.hour
        elif func_name == "minute":
            target[result_col] = dt.dt.minute
        elif func_name == "second":
            target[result_col] = dt.dt.second
        elif func_name in ("datedif", "days"):
            end_col = params.get("end_column")
            if not end_col or end_col not in target.columns:
                return _err(f"excel_date {func_name}: end_column '{end_col}' not found")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt2 = pd.to_datetime(target[end_col], errors="coerce")
            unit = (params.get("unit") or "D").upper()
            diff = dt2 - dt
            if unit == "D":
                target[result_col] = diff.dt.days
            elif unit == "M":
                target[result_col] = (dt2.dt.year - dt.dt.year) * 12 + (dt2.dt.month - dt.dt.month)
            elif unit == "Y":
                target[result_col] = dt2.dt.year - dt.dt.year
            else:
                target[result_col] = diff.dt.days
        elif func_name == "edate":
            months = int(params.get("months", 1))
            from dateutil.relativedelta import relativedelta
            target[result_col] = dt.apply(
                lambda d: (d + relativedelta(months=months)).strftime("%Y-%m-%d")
                if pd.notna(d) else None
            )
        elif func_name == "networkdays":
            end_col = params.get("end_column")
            if not end_col or end_col not in target.columns:
                return _err(f"excel_date networkdays: end_column '{end_col}' not found")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt2 = pd.to_datetime(target[end_col], errors="coerce")
            def _bdays(row):
                try:
                    return int(np.busday_count(
                        row[column].date(), row[end_col].date()
                    )) + 1
                except Exception:
                    return None
            target[result_col] = target[[column, end_col]].apply(_bdays, axis=1)
        else:
            return _err(f"excel_date: unknown function '{func_name}'")
    except Exception as exc:
        return _err(f"excel_date '{func_name}' failed: {exc}")

    return _ok(result_type="message", data_changed=True, df=target,
               summary=f"{func_name.upper()}({column}) → column '{result_col}' added.",
               meta={"func": func_name, "column": column, "result_col": result_col})


# ===========================================================================
# DISPATCH TABLE
# ===========================================================================

OPERATIONS = {
    # cleaning
    "clean_duplicates": clean_duplicates,
    "clean_missing": clean_missing,
    "clean_types": clean_types,
    "clean_whitespace": clean_whitespace,
    "clean_case": clean_case,
    "clean_outliers": clean_outliers,
    "clean_rename": clean_rename,
    "clean_drop_columns": clean_drop_columns,
    # filtering / sorting
    "filter": filter_rows,
    "sort": sort_rows,
    # aggregation
    "aggregate": group_aggregate,
    "pivot": pivot_table,
    # statistics
    "describe": stats_describe,
    "correlation": stats_correlation,
    "value_counts": stats_value_counts,
    "summary": stats_summary,
    # transforms
    "transform_replace": transform_replace,
    "transform_add_column": transform_add_column,
    "transform_string": transform_string,
    "transform_date_format": transform_date_format,
    "transform_math": transform_math,
    # excel-equivalent formulas  ← NEW
    "excel_formula": excel_formula,
    "excel_lookup": excel_lookup,
    "excel_conditional": excel_conditional,
    "excel_text": excel_text,
    "excel_date": excel_date,
}


def run_operation(name, df, params):
    """Dispatch to the named operation. Raises KeyError if unknown."""
    func = OPERATIONS.get(name)
    if func is None:
        return _err(f"Unknown operation: {name!r}. Available: {sorted(OPERATIONS)}")
    try:
        return func(df, params or {})
    except Exception as exc:
        return _err(f"{name} raised an error: {exc}")
