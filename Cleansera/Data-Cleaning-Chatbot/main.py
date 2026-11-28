"""Cleansera - Automated Data Analysis Agent.

Pipeline:
    source (file/url/api/mysql) -> profile -> parse(NL) -> validate -> execute
    -> visualize (charts/tables/summaries) -> follow-up (context retained)

The Flask layer is intentionally thin: it owns the session store and HTTP
endpoints, while all analysis logic lives in the ``engine`` package.
"""

from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS

import pandas as pd
import numpy as np
import os
import json
import re
import uuid
import math
from io import BytesIO
from datetime import datetime

from dotenv import load_dotenv

from engine import (
    get_data_profile,
    safe_to_records,
    auto_source,
    OperationParser,
    OperationExecutor,
    Visualizer,
    get_excel_sheets,
    load_excel_sheet,
    generate_interview_questions,
    build_excel_report,
    build_pdf_report,
    build_csv_report,
    analytic_numeric_columns,
    analytic_categorical_columns,
    analytic_datetime_columns,
)

app = Flask(__name__)
CORS(app)

load_dotenv()

# Use an absolute path so uploads work regardless of the working directory.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Reload .env from the project folder explicitly — this works even when
# python main.py is run from a different directory.
load_dotenv(os.path.join(_BASE_DIR, ".env"), override=False)
app.config["UPLOAD_FOLDER"] = os.path.join(_BASE_DIR, "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(_BASE_DIR, "cleaned"), exist_ok=True)

# ---------------------------------------------------------------------------
# Groq configuration  — validated at startup
# ---------------------------------------------------------------------------
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

client   = None
HAS_GROQ = False
_KEY_ERROR = ""   # human-readable reason if key is invalid


def _init_groq(api_key: str):
    """Try to initialise and validate a Groq client.
    Returns (client, True, "") on success or (None, False, reason) on failure.
    """
    global GROQ_MODEL

    if not api_key or not api_key.strip():
        return None, False, "GROQ_API_KEY is not set."

    api_key = api_key.strip()

    if not api_key.startswith("gsk_"):
        return None, False, "Key does not start with 'gsk_' — check for copy/paste errors."
    if len(api_key) < 40:
        return None, False, f"Key looks truncated ({len(api_key)} chars)."

    try:
        from groq import Groq as _Groq
        c = _Groq(api_key=api_key)

        # Try the configured model first; if it's not available on this
        # account, fall back through a list of common chat models.
        fallback_models = [
            GROQ_MODEL,
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "llama-3.3-70b-versatile",
            "llama3-70b-8192",
            "mixtral-8x7b-32768",
        ]
        last_err = None
        for model in fallback_models:
            try:
                c.chat.completions.create(
                    messages=[{"role": "user", "content": "hi"}],
                    model=model,
                    max_tokens=1,
                )
                # Success — record which model is actually working
                if model != GROQ_MODEL:
                    print(f"  Note: '{GROQ_MODEL}' not available; using '{model}' instead.")
                    GROQ_MODEL = model
                return c, True, ""
            except Exception as e:
                last_err = e
                if "404" in str(e) or "model_not_found" in str(e):
                    continue   # try next model
                # Non-404 error (auth, rate-limit, etc.) — stop trying
                break

        # All models failed
        msg = str(last_err)
        if "401" in msg or "invalid_api_key" in msg:
            return None, False, (
                "API key is invalid or revoked. "
                "Go to https://console.groq.com/keys and create a new key."
            )
        return None, False, f"Groq error: {msg}"

    except Exception as e:
        return None, False, f"Could not initialise Groq client: {e}"


# Run validation at startup
_raw_key = os.getenv("GROQ_API_KEY", "")
client, HAS_GROQ, _KEY_ERROR = _init_groq(_raw_key)

if HAS_GROQ:
    print(f"✓ Groq API key validated. Model: {GROQ_MODEL}")
else:
    print(f"✗ Groq not available: {_KEY_ERROR}")
    print("  The app will still work for file loading, cleaning, filtering,")
    print("  aggregation, stats and charts — only AI chat requires a valid key.")
    print("  Set a valid key: set GROQ_API_KEY=gsk_... then restart, or POST")
    print("  /api/set_key with {\"api_key\": \"gsk_...\"} at runtime.")


def call_groq_api(prompt, conversation_history=None):
    """Call Groq with optional conversation history for follow-up context."""
    if not client:
        raise Exception(
            f"Groq not configured. {_KEY_ERROR or 'Set GROQ_API_KEY and restart.'}"
        )
    messages = []
    if conversation_history:
        for msg in conversation_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})

    chat_completion = client.chat.completions.create(
        messages=messages,
        model=GROQ_MODEL,
        temperature=0.4,
        max_tokens=2000,
    )
    return chat_completion.choices[0].message.content


# ---------------------------------------------------------------------------
# Engine instances
# ---------------------------------------------------------------------------
parser = OperationParser(client, GROQ_MODEL, call_groq_api)
executor = OperationExecutor(Visualizer())

# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------
sessions = {}


def _new_session(df, source_meta):
    """Create a session with dataframe history + conversation context."""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "dataframes": [df.copy()],
        "conversation": [],                 # {role, content} - context for follow-ups
        "last_result": None,                # last operation envelope (for follow-up refs)
        "source": source_meta,
        "mysql_engine": source_meta.get("engine") if source_meta else None,
    }
    return session_id


# Datetime coercion is handled inside the loaders (engine.data_sources), so the
# working DataFrame is already typed correctly by the time a session is created.


def _analyze_initial(df):
    """Auto-run an initial analysis on upload.

    Returns a static profile-based analysis when Groq is unavailable, and
    an LLM-generated analysis when it is.  In both cases, chart suggestions
    use only analytically meaningful columns (IDs excluded).
    """
    profile  = get_data_profile(df)
    an_num   = analytic_numeric_columns(df)
    an_cat   = analytic_categorical_columns(df)
    an_dt    = analytic_datetime_columns(df)

    # ── Smart plot selection (shared between static and LLM paths) ──────────
    def _smart_plots():
        plots = []
        # 1. Revenue/amount distribution
        # Pick the best revenue/amount column by priority score
        _REV_SCORE = {
            "revenue": 10, "total": 9, "amount": 9, "sales": 8,
            "income": 7, "profit": 7, "spend": 6, "value": 5,
            "price": 4, "cost": 3,
        }

        def _rscore(col):
            lo = col.lower()
            return max((_REV_SCORE.get(kw, 0) for kw in _REV_SCORE if kw in lo),
                       default=0)

        rev_col = None
        best = 0
        for c in an_num:
            s = _rscore(c)
            if s > best:
                best, rev_col = s, c
        if rev_col is None and an_num:
            rev_col = an_num[0]
        if rev_col:
            plots.append({"type": "histogram", "x": rev_col,
                          "title": f"Distribution of {rev_col}"})
        # 2. Categorical × revenue bar chart
        if an_cat and rev_col:
            plots.append({"type": "bar", "x": an_cat[0], "y": rev_col,
                          "title": f"{rev_col} by {an_cat[0]}"})
        # 3. Date trend
        if an_dt and rev_col and len(plots) < 4:
            plots.append({"type": "line", "x": an_dt[0], "y": rev_col,
                          "title": f"{rev_col} over time"})
        # 4. Second analytic numeric distribution
        second = next((c for c in an_num if c != rev_col), None)
        if second and len(plots) < 4:
            plots.append({"type": "histogram", "x": second,
                          "title": f"Distribution of {second}"})
        return plots

    # ── No-Groq static path ─────────────────────────────────────────────────
    if not HAS_GROQ:
        num_missing  = sum(profile["missing_values"].values())
        dup_count    = int(df.duplicated().sum())
        suggestions  = []
        if num_missing > 0:
            suggestions.append(
                f"Handle {num_missing} missing value(s) — try 'fill missing values' "
                "or 'drop rows with nulls'."
            )
        if dup_count > 0:
            suggestions.append(
                f"Remove {dup_count} duplicate row(s) — type 'remove duplicate rows'."
            )
        if an_num:
            suggestions.append(
                f"Run descriptive statistics: {', '.join(an_num[:4])}."
            )
        if an_cat:
            suggestions.append(
                f"Explore value counts for: {', '.join(an_cat[:3])}."
            )
        suggestions.append("Ask me for a bar chart, histogram, or correlation analysis.")

        return json.dumps({
            "summary": (
                f"Dataset loaded: {profile['rows']} rows × "
                f"{len(profile['columns'])} columns. "
                f"{len(an_num)} analytic numeric column(s), "
                f"{len(an_cat)} categorical. "
                f"{num_missing} missing cell(s). "
                f"{dup_count} duplicate row(s). "
                "(AI analysis skipped — Groq API key not configured.)"
            ),
            "suggestions": suggestions,
            "recommended_plots": _smart_plots(),
        })

    # ── LLM path ────────────────────────────────────────────────────────────
    # Build a focused profile that only shows analytic columns so the LLM
    # never suggests ID columns in its plot recommendations.
    focused_profile = {
        "rows":                  profile["rows"],
        "columns":               profile["columns"],
        "analytic_numeric":      an_num,
        "categorical":           an_cat,
        "datetime":              an_dt,
        "identifier_columns":    [c for c in profile["columns"] if c not in an_num
                                   and c not in an_cat and c not in an_dt],
        "missing_values":        profile["missing_values"],
        "sample_values":         profile["sample_values"],
    }
    prompt = f"""You are a professional data analyst. Analyze this dataset and provide actionable insights.

IMPORTANT: The identifier_columns list contains ID/key columns. NEVER use those as chart axes or analytical metrics.

Dataset Profile:
{json.dumps(focused_profile, indent=2)}

Return a JSON object with:
1. "summary": 2-3 sentence dataset overview (mention rows, key numeric columns, data quality issues)
2. "suggestions": list of 3-5 specific, actionable cleaning/analysis recommendations
3. "recommended_plots": list of 2-4 chart objects, each:
   {{"type":"histogram|bar|line|scatter|box", "x":"<analytic_col>", "y":"<analytic_col_or_null>", "title":"<meaningful title>"}}

Rules for recommended_plots:
- ONLY use columns from analytic_numeric, categorical, or datetime lists
- NEVER use identifier_columns as x or y
- histogram: set y to null
- bar: x=categorical, y=numeric (aggregated mean/sum implied)
- line: x=datetime, y=numeric
- scatter: x=numeric, y=numeric (both must be analytic)
- box: x=categorical (optional), y=numeric

Return ONLY valid JSON, no markdown."""

    try:
        text = call_groq_api(prompt)
        text = text.replace("```json", "").replace("```", "").strip()
        # Parse and validate — ensure no ID columns slipped through
        parsed = json.loads(text)
        id_cols_set = set(focused_profile["identifier_columns"])
        safe_plots  = []
        for p in parsed.get("recommended_plots", []):
            if p.get("x") in id_cols_set or p.get("y") in id_cols_set:
                continue   # silently drop any chart that uses an ID column
            safe_plots.append(p)
        # Always guarantee at least one meaningful chart
        if not safe_plots:
            safe_plots = _smart_plots()
        parsed["recommended_plots"] = safe_plots[:4]
        return json.dumps(parsed)
    except Exception:
        # LLM unavailable or returned invalid JSON — fall back to static
        return json.dumps({
            "summary": (
                f"Dataset loaded: {profile['rows']} rows × "
                f"{len(profile['columns'])} columns. "
                f"{len(an_num)} analytic numeric column(s), {len(an_cat)} categorical. "
                f"{sum(profile['missing_values'].values())} missing cell(s). "
                f"{int(df.duplicated().sum())} duplicate row(s)."
            ),
            "suggestions": [
                "Run a summary analysis to see statistics.",
                "Check for missing values and duplicates.",
                "Ask for a bar chart or histogram to explore distributions.",
            ],
            "recommended_plots": _smart_plots(),
        })


# ---------------------------------------------------------------------------
# Routes - pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("start.html")


@app.route("/index")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Routes - health
# ---------------------------------------------------------------------------
@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": GROQ_MODEL,
        "api_status": "configured" if HAS_GROQ else "not_configured",
        "api_error": _KEY_ERROR if not HAS_GROQ else None,
        "features": [
            "multi_source_ingestion",
            "reusable_analysis_engine",
            "nl_to_structured_operations",
            "validated_execution",
            "auto_charts_tables_summaries",
            "context_aware_followups",
            "pagination", "search",
        ],
    })


@app.route("/api/set_key", methods=["POST"])
def set_key():
    """Update the Groq API key at runtime without restarting the server.

    Body: {"api_key": "gsk_..."}
    """
    global client, HAS_GROQ, _KEY_ERROR, parser

    data = request.get_json(silent=True) or {}
    new_key = (data.get("api_key") or "").strip()

    if not new_key:
        return jsonify({"success": False, "error": "api_key field is required"}), 400

    new_client, ok, reason = _init_groq(new_key)
    if ok:
        client   = new_client
        HAS_GROQ = True
        _KEY_ERROR = ""
        # Rebuild parser with the new client
        parser = OperationParser(client, GROQ_MODEL, call_groq_api)
        # Also persist to .env so restarts remember it
        env_path = os.path.join(_BASE_DIR, ".env")
        _write_env_key(env_path, new_key)
        return jsonify({"success": True, "message": f"Groq key validated. Model: {GROQ_MODEL}"})
    else:
        return jsonify({"success": False, "error": reason}), 400


def _write_env_key(env_path: str, key: str):
    """Write / update GROQ_API_KEY in the .env file."""
    try:
        lines = []
        updated = False
        if os.path.exists(env_path):
            with open(env_path, "r") as fh:
                lines = fh.readlines()
            for i, line in enumerate(lines):
                if line.startswith("GROQ_API_KEY"):
                    lines[i] = f"GROQ_API_KEY={key}\n"
                    updated = True
                    break
        if not updated:
            lines.append(f"GROQ_API_KEY={key}\n")
        with open(env_path, "w") as fh:
            fh.writelines(lines)
    except Exception:
        pass  # non-critical — key is already in memory


# ---------------------------------------------------------------------------
# Routes - data sourcing
# ---------------------------------------------------------------------------
@app.route("/api/dataset_info", methods=["POST"])
def dataset_info():
    """Return quick dataset stats including duplicate count for the sidebar."""
    data       = request.get_json() or {}
    session_id = data.get("session_id")
    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session"}), 400
    df = sessions[session_id]["dataframes"][-1]
    an_num = analytic_numeric_columns(df)
    return jsonify({
        "success":          True,
        "rows":             int(len(df)),
        "cols":             int(len(df.columns)),
        "numeric":          int(len(df.select_dtypes(include="number").columns)),
        "analytic_numeric": int(len(an_num)),
        "missing":          int(df.isna().sum().sum()),
        "duplicates":       int(df.duplicated().sum()),
        "analytic_columns": an_num,
    })


@app.route("/api/upload", methods=["POST"])
def upload():
    """File upload — supports CSV, Excel (.xlsx/.xls), JSON, Parquet, XML."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file field in request"})

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "No file selected"})

    # Sanitise filename to avoid directory traversal.
    from werkzeug.utils import secure_filename
    safe_name = secure_filename(file.filename)
    if not safe_name:
        safe_name = "upload_" + str(uuid.uuid4())[:8]

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    try:
        file.save(file_path)
    except Exception as e:
        return jsonify({"success": False, "error": f"Could not save file: {e}"})

    try:
        from engine.data_sources import load_from_file
        df, meta = load_from_file(file_path)
    except Exception as e:
        # Keep the saved file for debugging but always return a JSON error.
        return jsonify({"success": False, "error": f"Failed reading file: {e}"})

    if df is None or len(df) == 0:
        return jsonify({"success": False, "error": "File was read but contained no rows"})

    # Persist the server-side path in meta so sheet-switching can find the file.
    meta["file_path"] = file_path
    session_id = _new_session(df, meta)
    profile = get_data_profile(df)
    return jsonify({
        "success": True,
        "session_id": session_id,
        "preview": safe_to_records(df, limit=100, page=0),
        "profile": profile,
        "ai_analysis": _analyze_initial(df),
        "total_rows": int(len(df)),
        "source": {k: v for k, v in meta.items() if k != "file_path"},  # don't expose server path
    })


@app.route("/api/source", methods=["POST"])
def source_data():
    """Automated data sourcing from file/url/api/mysql via a config dict.

    Body: {"source": "file|url|api|mysql", ...source-specific fields...}
    For 'file', multipart 'file' field is accepted for convenience.
    """
    payload = request.get_json(silent=True) or {}

    # Allow multipart file via this endpoint too.
    if "file" in request.files and not payload.get("source"):
        return upload()

    try:
        # File uploads sent as multipart under /api/source.
        if payload.get("source") == "file" and "file" in request.files:
            file = request.files["file"]
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)
            payload = {"source": "file", "path": path}

        df, meta = auto_source(payload)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

    if df is None or len(df) == 0:
        return jsonify({"success": False, "error": "No data found in the source."}), 400

    session_id = _new_session(df, meta)
    profile = get_data_profile(df)

    # Do not echo connection secrets back to the client.
    safe_meta = {k: v for k, v in meta.items()
                 if k not in ("engine", "password") and not k.startswith("password")}
    return jsonify({
        "success": True,
        "session_id": session_id,
        "preview": safe_to_records(df, limit=100, page=0),
        "profile": profile,
        "ai_analysis": _analyze_initial(df),
        "total_rows": int(len(df)),
        "source": safe_meta,
    })


# ---------------------------------------------------------------------------
# Routes - pagination / search (unchanged behaviour, ported to sessions)
# ---------------------------------------------------------------------------
@app.route("/api/get_page", methods=["POST"])
def get_page():
    data = request.get_json() or {}
    session_id = data.get("session_id")
    page = data.get("page", 1)
    rows_per_page = data.get("rows_per_page", 50)
    search_query = data.get("search_query", "").strip()

    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session_id"}), 400

    df = sessions[session_id]["dataframes"][-1]
    if search_query:
        mask = df.astype(str).apply(
            lambda row: row.str.contains(search_query, case=False, na=False).any(),
            axis=1,
        )
        filtered_df = df[mask]
    else:
        filtered_df = df

    total_rows = len(filtered_df)
    total_pages = math.ceil(total_rows / rows_per_page) if total_rows > 0 else 1
    start = (page - 1) * rows_per_page
    page_data = filtered_df.iloc[start:start + rows_per_page]

    return jsonify({
        "success": True,
        "preview": safe_to_records(page_data),
        "page": page,
        "total_pages": total_pages,
        "total_rows": total_rows,
        "rows_per_page": rows_per_page,
    })


@app.route("/api/search", methods=["POST"])
def search():
    data = request.get_json() or {}
    session_id = data.get("session_id")
    query = data.get("query", "").strip()
    page = data.get("page", 1)
    rows_per_page = data.get("rows_per_page", 50)

    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session_id"}), 400
    if not query:
        return jsonify({"success": False, "error": "Empty search query"}), 400

    df = sessions[session_id]["dataframes"][-1]
    try:
        column_searches = re.findall(r"(\w+):([^\s]+)", query)
        if column_searches:
            mask = pd.Series([True] * len(df))
            for col_name, search_value in column_searches:
                if col_name in df.columns:
                    col_data = df[col_name]
                    if pd.api.types.is_numeric_dtype(col_data):
                        try:
                            mask &= col_data == float(search_value)
                        except ValueError:
                            mask &= col_data.astype(str).str.contains(
                                search_value, case=False, na=False)
                    else:
                        mask &= col_data.astype(str).str.contains(
                            search_value, case=False, na=False, regex=False)
            filtered_df = df[mask]
        else:
            mask = df.astype(str).apply(
                lambda row: row.str.contains(query, case=False, na=False, regex=False).any(),
                axis=1,
            )
            filtered_df = df[mask]

        total_results = len(filtered_df)
        total_pages = math.ceil(total_results / rows_per_page) if total_results > 0 else 1
        start = (page - 1) * rows_per_page
        results = safe_to_records(filtered_df.iloc[start:start + rows_per_page])
        return jsonify({
            "success": True,
            "results": results,
            "total_results": total_results,
            "total_pages": total_pages,
            "page": page,
            "rows_per_page": rows_per_page,
            "query": query,
        })
    except Exception as e:
        return jsonify({"success": False, "error": f"Search failed: {e}"}), 500


# ---------------------------------------------------------------------------
# Routes - the agent chat (NL -> structured op -> validate -> execute -> viz)
# ---------------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    session_id = data.get("session_id")
    message = data.get("message", "")

    if not session_id or session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = sessions[session_id]
    df = session["dataframes"][-1]
    conversation = session["conversation"]
    source_type = (session.get("source") or {}).get("source_type")

    # Record the user message for follow-up context.
    conversation.append({"role": "user", "content": message})

    profile = get_data_profile(df)

    # 1) Parse natural language into a structured operation spec.
    spec = parser.parse(message, profile, conversation[:-1], source_type)

    # 2) Validate + execute the spec.
    result = executor.execute(spec, df, session)

    # 3) Persist mutations + update context for follow-ups.
    # Always compute dataset_info so the sidebar refreshes after every operation,
    # not just when rows/columns actually changed.
    from engine import analytic_numeric_columns as _an_num

    def _make_dataset_info(target_df):
        return {
            "rows":             int(len(target_df)),
            "cols":             int(len(target_df.columns)),
            "numeric":          int(len(target_df.select_dtypes(include="number").columns)),
            "analytic_numeric": int(len(_an_num(target_df))),
            "missing":          int(target_df.isna().sum().sum()),
            "duplicates":       int(target_df.duplicated().sum()),
        }

    if result.get("data_changed") and result.get("df") is not None:
        new_df = result["df"]
        session["dataframes"].append(new_df.copy())
        new_profile = get_data_profile(new_df)
        result["profile"]      = new_profile
        result["preview"]      = safe_to_records(new_df, limit=100, page=0)
        result["total_rows"]   = int(len(new_df))
        result["dataset_info"] = _make_dataset_info(new_df)
    else:
        result["profile"]      = profile
        # Still send sidebar stats so the UI always stays in sync
        result["dataset_info"] = _make_dataset_info(df)

    # Compose a narrative summary for the chat + store last result for follow-ups.
    summary = Visualizer().summarize(result, profile)
    result["narrative"] = summary
    session["last_result"] = {k: v for k, v in result.items() if k != "df"}

    # Strip the raw DataFrame before sending over JSON.
    result.pop("df", None)
    result["operation"] = spec.get("operation")

    # Record assistant turn in conversation context.
    conversation.append({"role": "assistant", "content": summary})

    return jsonify(result)


# ---------------------------------------------------------------------------
# Routes - undo / download
# ---------------------------------------------------------------------------
@app.route("/api/undo", methods=["POST"])
def undo():
    data = request.get_json() or {}
    session_id = data.get("session_id")
    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session"})

    if len(sessions[session_id]["dataframes"]) <= 1:
        return jsonify({"success": False, "error": "No undo available"})

    sessions[session_id]["dataframes"].pop()
    df = sessions[session_id]["dataframes"][-1]
    from engine import analytic_numeric_columns
    return jsonify({
        "success": True,
        "preview": safe_to_records(df, limit=100, page=0),
        "profile": get_data_profile(df),
        "total_rows": int(len(df)),
        "dataset_info": {
            "rows":             int(len(df)),
            "cols":             int(len(df.columns)),
            "numeric":          int(len(df.select_dtypes(include="number").columns)),
            "analytic_numeric": int(len(analytic_numeric_columns(df))),
            "missing":          int(df.isna().sum().sum()),
            "duplicates":       int(df.duplicated().sum()),
        },
    })


@app.route("/api/download", methods=["POST"])
def download():
    data = request.get_json() or {}
    session_id = data.get("session_id")
    if not session_id or session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400

    df = sessions[session_id]["dataframes"][-1]
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="cleaned_data.csv",
                     mimetype="text/csv")


# ---------------------------------------------------------------------------
# Routes - Excel sheet inspection
# ---------------------------------------------------------------------------
@app.route("/api/excel_sheets", methods=["POST"])
def excel_sheets():
    """Return the list of sheet names for an already-uploaded Excel file.

    Body: {"session_id": "...", "file_path": "..."}
    The file_path is the absolute server-side path stored in the session meta.
    """
    data = request.get_json() or {}
    session_id = data.get("session_id")
    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session"}), 400

    source = sessions[session_id].get("source", {})
    # We store the file path in source["file_path"] during upload.
    file_path = source.get("file_path") or data.get("file_path")
    if not file_path or not os.path.exists(file_path):
        return jsonify({"success": False, "error": "File path not available"}), 400

    try:
        sheets = get_excel_sheets(file_path)
        return jsonify({"success": True, "sheets": sheets,
                        "current_sheet": source.get("sheet_name", sheets[0])})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/load_sheet", methods=["POST"])
def load_sheet():
    """Switch to a different sheet of an already-uploaded Excel file."""
    data = request.get_json() or {}
    session_id  = data.get("session_id")
    sheet_name  = data.get("sheet_name")

    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session"}), 400
    if sheet_name is None:
        return jsonify({"success": False, "error": "sheet_name required"}), 400

    source    = sessions[session_id].get("source", {})
    file_path = source.get("file_path")
    if not file_path or not os.path.exists(file_path):
        return jsonify({"success": False, "error": "Original file no longer on disk"}), 400

    try:
        df, meta = load_excel_sheet(file_path, sheet_name)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

    # Reset the session DataFrame to the new sheet.
    meta["file_path"] = file_path
    sessions[session_id]["dataframes"] = [df.copy()]
    sessions[session_id]["source"] = meta

    profile = get_data_profile(df)
    return jsonify({
        "success": True,
        "sheet_name": sheet_name,
        "preview": safe_to_records(df, limit=100, page=0),
        "profile": profile,
        "total_rows": int(len(df)),
    })


# ---------------------------------------------------------------------------
# Routes - Interview question generator
# ---------------------------------------------------------------------------
@app.route("/api/interview", methods=["POST"])
def interview():
    """Generate graded data-engineering interview questions from the dataset.

    Body: {"session_id": "..."}
    Returns: {"success": true, "questions": [...], "total": N}
    """
    data = request.get_json() or {}
    session_id = data.get("session_id")

    if not session_id or session_id not in sessions:
        return jsonify({"success": False, "error": "Invalid session"}), 400

    df = sessions[session_id]["dataframes"][-1]

    # Pass the Groq call function only when available; interview engine
    # works fully without it and just skips the LLM-generated questions.
    groq_fn = call_groq_api if HAS_GROQ else None

    try:
        questions = generate_interview_questions(df, groq_call=groq_fn)
        # Group by level for the UI.
        by_level = {}
        for q in questions:
            lvl = q.get("level", "Mid")
            by_level.setdefault(lvl, []).append(q)

        return jsonify({
            "success": True,
            "questions": questions,
            "by_level": by_level,
            "total": len(questions),
            "levels": list(by_level.keys()),
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ---------------------------------------------------------------------------
# Routes - Business report download
# ---------------------------------------------------------------------------
@app.route("/api/report/<fmt>", methods=["POST"])
def report(fmt):
    """Generate and download a business report.

    URL: /api/report/excel  |  /api/report/pdf  |  /api/report/csv
    Body: {"session_id": "..."}
    """
    data = request.get_json() or {}
    session_id = data.get("session_id")

    if not session_id or session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400
    if fmt not in ("excel", "pdf", "csv"):
        return jsonify({"error": "fmt must be excel, pdf, or csv"}), 400

    df      = sessions[session_id]["dataframes"][-1]
    profile = get_data_profile(df)
    meta    = sessions[session_id].get("source", {})

    try:
        if fmt == "excel":
            buf      = build_excel_report(df, profile, meta)
            mimetype = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            filename = "cleansera_report.xlsx"
        elif fmt == "pdf":
            buf      = build_pdf_report(df, profile, meta)
            mimetype = "application/pdf"
            filename = "cleansera_report.pdf"
        else:
            buf      = build_csv_report(df)
            mimetype = "text/csv"
            filename = "cleansera_data.csv"

        return send_file(buf, as_attachment=True,
                         download_name=filename, mimetype=mimetype)
    except Exception as e:
        return jsonify({"error": f"Report generation failed: {e}"}), 500


# ---------------------------------------------------------------------------
# Routes - Multi-file merge
# ---------------------------------------------------------------------------
@app.route("/api/merge_files", methods=["POST"])
def merge_files():
    """Merge (outer join or concat) two sessions into a new one.

    Body: {
      "session_a": "...",
      "session_b": "...",
      "strategy": "concat" | "inner_join" | "left_join" | "outer_join",
      "on": ["col1"]   // required for joins
    }
    """
    data = request.get_json() or {}
    sid_a    = data.get("session_a")
    sid_b    = data.get("session_b")
    strategy = data.get("strategy", "concat")
    on_cols  = data.get("on", [])

    if not sid_a or sid_a not in sessions:
        return jsonify({"success": False, "error": "session_a is invalid"}), 400
    if not sid_b or sid_b not in sessions:
        return jsonify({"success": False, "error": "session_b is invalid"}), 400

    df_a = sessions[sid_a]["dataframes"][-1]
    df_b = sessions[sid_b]["dataframes"][-1]

    try:
        if strategy == "concat":
            merged = pd.concat([df_a, df_b], ignore_index=True)
        elif strategy in ("inner_join", "left_join", "outer_join"):
            how = {"inner_join": "inner", "left_join": "left", "outer_join": "outer"}[strategy]
            if not on_cols:
                # Find common columns automatically.
                on_cols = list(set(df_a.columns) & set(df_b.columns))
                if not on_cols:
                    return jsonify({
                        "success": False,
                        "error": "No common columns found for joining. Use 'concat' strategy."
                    }), 400
            merged = pd.merge(df_a, df_b, on=on_cols, how=how)
        else:
            return jsonify({"success": False, "error": f"Unknown strategy: {strategy}"}), 400

        new_sid = _new_session(merged, {
            "source_type": "merged",
            "strategy": strategy,
            "session_a": sid_a,
            "session_b": sid_b,
        })
        profile = get_data_profile(merged)
        return jsonify({
            "success": True,
            "session_id": new_sid,
            "preview": safe_to_records(merged, limit=100, page=0),
            "profile": profile,
            "total_rows": int(len(merged)),
            "strategy": strategy,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    print("Cleansera Automated Analysis Agent")
    print(f"Model: {GROQ_MODEL} | Groq: {'on' if HAS_GROQ else 'off'}")
    print("Sources: file / url / api / mysql")
    port = int(os.environ.get("PORT", 5000))
    print(f"Server: http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
