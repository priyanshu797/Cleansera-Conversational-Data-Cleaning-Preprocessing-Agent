"""Shared helpers used across the analysis engine."""

import json
import math
import re

import numpy as np
import pandas as pd


def safe_to_records(df: pd.DataFrame, limit=None, page=0):
    """Convert a DataFrame to a JSON-serialisable list of dicts.

    ``limit`` enables server-side pagination.  Dates are emitted in ISO format
    and NaN/NaT values become ``None`` so the result is valid JSON.
    """
    if df is None or len(df) == 0:
        return []

    if limit is None:
        sub = df
    else:
        start = page * limit
        end = start + limit
        sub = df.iloc[start:end]

    # Drop pandas indices, replace NaN/NaT with None for clean JSON.
    return json.loads(sub.to_json(orient="records", date_format="iso"))


def get_data_profile(df: pd.DataFrame):
    """Return a comprehensive, JSON-safe profile of a DataFrame."""
    profile = {
        "columns": df.columns.tolist(),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "unique_values": {col: int(df[col].nunique(dropna=True)) for col in df.columns},
        "rows": int(len(df)),
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category", "bool"]).columns.tolist(),
        "datetime_columns": df.select_dtypes(include=["datetime64"]).columns.tolist(),
    }
    # Sample values per column (first 5 non-null) for LLM context.
    profile["sample_values"] = {}
    for col in df.columns:
        samples = df[col].dropna().head(5).tolist()
        profile["sample_values"][col] = [str(s) for s in samples]
    return profile


def parse_json_response(text):
    """Robustly extract a JSON object from an LLM response.

    Handles markdown fences, surrounding prose and unquoted keys.
    """
    if not text:
        return {"operation": "message", "params": {"content": "No response from model."}}

    txt = text.strip()
    # Strip markdown code fences.
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    txt = txt.strip()

    try:
        return json.loads(txt)
    except Exception:
        pass

    # Fall back to locating the first {...} block.
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = txt[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            # Last resort: quote bare keys.
            try:
                fixed = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', candidate)
                return json.loads(fixed)
            except Exception:
                pass

    return {"operation": "message", "params": {"content": text.strip()}}


def safe_float(value):
    """Return a float or ``None`` without raising."""
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def json_safe(obj):
    """Recursively convert a Python object to a JSON-serialisable structure."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    try:
        return str(obj)
    except Exception:
        return None
