"""Natural-language → structured operation spec.

The parser maps free-text user instructions onto a closed vocabulary of
structured operations.  This keeps execution safe (no arbitrary Python eval)
while covering every Excel-equivalent capability the user expects.

Key design decisions:
- ZERO clarification for direct instructions — always pick a reasonable default.
- Excel formula names (SUM, VLOOKUP, IF, etc.) map directly to operations.
- Conversation history (last 8 turns) lets follow-ups reference prior results.
"""

import json

from .utils import parse_json_response


# ---------------------------------------------------------------------------
# Operation schema — the LLM's vocabulary
# ---------------------------------------------------------------------------

OPERATION_SCHEMA = """
You may emit ONLY one of the following operation specs (JSON only, no markdown):

━━━━ DATA CLEANING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"clean","subop":"duplicates","params":{"keep":"first|last"}}
{"operation":"clean","subop":"missing","params":{"strategy":"drop|fill|interpolate","columns":[...],"fill_value":<any>,"fill_method":"ffill|bfill|mean|median|mode"}}
{"operation":"clean","subop":"types","params":{"column_types":{"col":"int|float|datetime|str|category"}}}
{"operation":"clean","subop":"whitespace","params":{"columns":[...]}}
{"operation":"clean","subop":"case","params":{"columns":[...],"case":"lower|upper|title|capitalize"}}
{"operation":"clean","subop":"outliers","params":{"columns":[...],"method":"iqr|zscore","threshold":<number>}}
{"operation":"clean","subop":"rename","params":{"mapping":{"old":"new"}}}
{"operation":"clean","subop":"drop_columns","params":{"columns":[...]}}

━━━━ TRANSFORM ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"transform","subop":"replace","params":{"column":"X","mapping":{"old":"new"}}}
{"operation":"transform","subop":"replace","params":{"column":"X","old":"val","new":"replacement"}}
{"operation":"transform","subop":"add_column","params":{"name":"NewCol","expression":"ColA * ColB"}}
{"operation":"transform","subop":"add_column","params":{"name":"NewCol","fill_value":0}}
{"operation":"transform","subop":"string","params":{"columns":[...],"operation":"upper|lower|strip|title|replace|split|extract","pattern":"...","replacement":"..."}}
{"operation":"transform","subop":"date_format","params":{"columns":[...],"input_format":"%d-%m-%Y","output_format":"%Y-%m-%d"}}
{"operation":"transform","subop":"date_format","params":{"columns":[...],"to_datetime":true}}
{"operation":"transform","subop":"math","params":{"columns":[...],"operation":"add|subtract|multiply|divide|round|abs|log|sqrt|normalize|standardize","value":<number>,"decimals":2}}

━━━━ FILTER & SORT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"filter","params":{"conditions":[{"column":"X","op":"==|!=|>|<|>=|<=|in|not_in|contains|startswith|endswith|between|isnull|notnull","value":<any>}],"logic":"and|or"}}
{"operation":"sort","params":{"columns":[...],"ascending":true|false}}

━━━━ EXCEL FORMULAS — SUM / AVERAGE / COUNT / MIN / MAX / MEDIAN ━━━━━━━━━━
{"operation":"excel_formula","params":{"func":"sum|average|count|min|max|median|std|var|product","column":"X"}}
{"operation":"excel_formula","params":{"func":"sum","column":"X","result_col":"NewCol"}}

━━━━ EXCEL CONDITIONAL FORMULAS — SUMIF / COUNTIF / AVERAGEIF ━━━━━━━━━━━━━
{"operation":"excel_formula","params":{"func":"sum|count|average","column":"X",
  "condition_col":"Y","condition_op":"==|!=|>|<|>=|<=|contains","condition_val":"value"}}

━━━━ EXCEL IF / IFS — CONDITIONAL COLUMN ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"excel_conditional","params":{"condition_col":"X","condition_op":"==|!=|>|<|>=|<=|contains|isnull|notnull|between",
  "condition_val":<any>,"true_value":"Yes","false_value":"No","result_col":"NewColName"}}

━━━━ EXCEL VLOOKUP / XLOOKUP ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"excel_lookup","params":{"lookup_value":"CUST001","lookup_col":"Customer ID",
  "return_col":"Total Amount","result_col":"Looked_Up_Value"}}

━━━━ EXCEL TEXT FUNCTIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"excel_text","params":{"func":"len|left|right|mid|trim|upper|lower|proper|find|substitute|text|concat","column":"X","result_col":"NewCol","n":3,"start":1,"find_text":"old","replace_text":"new"}}
{"operation":"excel_text","params":{"func":"concat","columns":["A","B","C"],"sep":" ","result_col":"Full"}}

━━━━ EXCEL DATE FUNCTIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"excel_date","params":{"func":"year|month|day|quarter|weekday|weeknum|hour|minute|second","column":"X","result_col":"NewCol"}}
{"operation":"excel_date","params":{"func":"datedif|days","column":"start_col","end_column":"end_col","unit":"D|M|Y","result_col":"Diff"}}
{"operation":"excel_date","params":{"func":"edate","column":"X","months":3,"result_col":"NewDate"}}

━━━━ AGGREGATION / PIVOT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"aggregate","params":{"group_by":[...],"aggregations":[{"column":"X","func":"count|sum|mean|median|min|max|std|var|first|last|nunique"}]}}
{"operation":"pivot","params":{"index":"X","columns":"Y","values":"Z","aggfunc":"mean|sum|count"}}

━━━━ STATISTICS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"stats","params":{"type":"describe|correlation|value_counts|summary","columns":[...],"column":"X","top":20}}

━━━━ VISUALIZE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"visualize","params":{"chart_type":"bar|pie|histogram|line|scatter|box|heatmap|area","x":"X","y":"Y","color":"C","title":"..."}}

━━━━ ANALYZE (full auto-analysis) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"analyze","params":{}}

━━━━ SQL STORE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"store_sql","params":{"db_type":"sqlite|mysql|postgresql","table":"name","if_exists":"replace|append","sqlite_path":"file.db"}}

━━━━ SQL QUERY (MySQL only) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"query","params":{"query":"SELECT ..."}}

━━━━ PLAIN ANSWER (no data op needed) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"operation":"message","params":{"content":"..."}}
"""


# ---------------------------------------------------------------------------
# Natural-language → Excel formula mapping hints
# (Help the LLM recognise shorthand without needing long examples)
# ---------------------------------------------------------------------------
_FORMULA_HINTS = """
EXCEL FORMULA SHORTCUTS (emit excel_formula unless stated otherwise):
  "sum of X"              → excel_formula  func=sum    column=X
  "total X"               → excel_formula  func=sum    column=X
  "average of X"          → excel_formula  func=average column=X
  "mean of X"             → excel_formula  func=average column=X
  "count rows / count X"  → excel_formula  func=count  column=X
  "max / minimum of X"    → excel_formula  func=max/min column=X
  "SUMIF X where Y=val"   → excel_formula  func=sum column=X condition_col=Y condition_val=val
  "COUNTIF X where Y>n"   → excel_formula  func=count column=X condition_col=Y condition_op=> condition_val=n
  "AVERAGEIF …"           → excel_formula  func=average + condition fields
  "IF col > n then A else B" → excel_conditional  condition_col=col condition_op=> condition_val=n true_value=A false_value=B  result_col=IF_col
  "VLOOKUP value in col return col2" → excel_lookup
  "find / lookup value …" → excel_lookup
  "YEAR of date col"      → excel_date func=year column=date_col
  "MONTH / DAY / QUARTER …" → excel_date
  "days between col1 and col2" → excel_date func=days
  "LEN of col"            → excel_text  func=len
  "LEFT 3 chars of col"   → excel_text  func=left n=3
  "CONCAT col1 col2"      → excel_text  func=concat columns=[col1,col2]
  "SUBSTITUTE / replace text in col" → excel_text func=substitute
  "sort by col asc/desc"  → sort
  "filter where col=val"  → filter
  "group by col sum of X" → aggregate
  "pivot col by col2 values X" → pivot
  "histogram / bar chart / pie of …" → visualize
  "correlation / heatmap" → stats type=correlation
  "describe / statistics" → stats type=describe
  "remove duplicates"     → clean subop=duplicates
  "fill missing"          → clean subop=missing strategy=fill
  "drop missing / null rows" → clean subop=missing strategy=drop
"""


class OperationParser:
    """Converts natural-language instructions into structured operation specs."""

    def __init__(self, groq_client, model, call_groq):
        self.client = groq_client
        self.model = model
        self._call_groq = call_groq

    @property
    def available(self):
        return self.client is not None

    def parse(self, message, profile, conversation_history=None, source_type=None):
        """Return a structured operation spec dict."""
        if not self.available:
            return {
                "operation": "message",
                "params": {
                    "content": (
                        "AI model is not configured (GROQ_API_KEY missing). "
                        "Direct operations still work — try: 'sum of Total Amount', "
                        "'filter where Age > 30', 'remove duplicates'."
                    )
                },
            }

        system_prompt = self._build_prompt(
            message, profile, conversation_history, source_type
        )
        try:
            raw  = self._call_groq(system_prompt, conversation_history)
            spec = parse_json_response(raw)
        except Exception as exc:
            spec = {
                "operation": "message",
                "params": {"content": f"I had trouble understanding that: {exc}"},
            }

        return self._normalize(spec, profile)

    def _build_prompt(self, message, profile, history, source_type):
        history_note = ""
        if history:
            recent = "\n".join(
                f"{m['role']}: {m['content']}" for m in history[-8:]
            )
            history_note = (
                "\n\nRECENT CONVERSATION "
                "(use for follow-ups — 'it', 'that column', 'previous result', 'yes'):\n"
                + recent
            )

        source_note = f"\n\nDATA SOURCE: {source_type}" if source_type else ""
        mysql_note  = (
            "\nNote: MySQL source is active — 'query' operations are available."
        ) if source_type == "mysql" else ""

        # Build a compact column listing for the prompt to save tokens
        col_list = []
        for col in profile.get("columns", []):
            dtype = profile.get("dtypes", {}).get(col, "object")
            col_list.append(f"  {col!r}: {dtype}")
        col_summary = "\n".join(col_list)

        return f"""You are Cleansera — an AI data analyst that works exactly like Excel but in plain English.
Convert the user request into ONE structured operation spec (JSON only, no markdown).

COLUMNS IN DATASET:
{col_summary}

Numeric columns: {profile.get("numeric_columns", [])}
Categorical columns: {profile.get("categorical_columns", [])}
Datetime columns: {profile.get("datetime_columns", [])}
Rows: {profile.get("rows", "?")}
{source_note}{mysql_note}
{history_note}

OPERATION SCHEMA:
{OPERATION_SCHEMA}

EXCEL FORMULA SHORTCUTS:
{_FORMULA_HINTS}

EXECUTION RULES — CRITICAL, FOLLOW EXACTLY:
1. NEVER emit "clarify" for a clear instruction. Always pick the best matching operation and execute it.
2. Use EXACT column names from the COLUMNS list above. Never invent column names.
3. For ambiguous column names, pick the MOST LIKELY match (e.g. "amount" → "Total Amount").
4. For follow-ups ("yes", "do it", "confirm", "proceed", "that column") — re-execute the last applicable operation from conversation history.
5. For Excel formula shortcuts (SUM, AVERAGE, COUNT, IF, VLOOKUP etc.) — use excel_formula / excel_conditional / excel_lookup immediately.
6. For fill missing values with no method specified — use strategy=fill fill_method=mean for numeric columns.
7. For sort with no direction specified — ascending=true.
8. For filter with no logic specified — logic=and.
9. For IF with no result column name — auto-generate result_col as "IF_<condition_col>".
10. Only emit "message" for pure questions (e.g. "what is a pivot table?") with zero data operations possible.

USER REQUEST: {message}

Respond with JSON only. No explanation, no markdown."""

    def _normalize(self, spec, profile):
        """Map compound specs to canonical engine names."""
        if not isinstance(spec, dict):
            return {"operation": "message", "params": {"content": str(spec)}}

        operation = spec.get("operation", "message")
        params    = spec.get("params", {}) or {}

        # ── CLEAN ─────────────────────────────────────────────────────────
        if operation == "clean":
            subop = spec.get("subop") or params.get("subop") or ""
            # Normalise fill_method aliases
            if subop == "missing":
                fm = params.get("fill_method", "")
                if fm in ("mean", "median", "mode"):
                    # These are handled by the engine as explicit fill strategies
                    params["strategy"] = "fill"
            engine_name = {
                "duplicates":   "clean_duplicates",
                "missing":      "clean_missing",
                "types":        "clean_types",
                "whitespace":   "clean_whitespace",
                "case":         "clean_case",
                "outliers":     "clean_outliers",
                "rename":       "clean_rename",
                "drop_columns": "clean_drop_columns",
            }.get(subop)
            if engine_name:
                return {"operation": engine_name, "params": params,
                        "explanation": spec.get("explanation", "")}
            return {"operation": "message",
                    "params": {"content": f"Unknown clean subop: {subop}"}}

        # ── TRANSFORM ─────────────────────────────────────────────────────
        if operation == "transform":
            subop = spec.get("subop") or params.get("subop") or ""
            engine_name = {
                "replace":     "transform_replace",
                "add_column":  "transform_add_column",
                "string":      "transform_string",
                "date_format": "transform_date_format",
                "math":        "transform_math",
            }.get(subop)
            if engine_name:
                return {"operation": engine_name, "params": params,
                        "explanation": spec.get("explanation", "")}
            return {"operation": "message",
                    "params": {"content": f"Unknown transform subop: {subop}"}}

        # ── STATS ─────────────────────────────────────────────────────────
        if operation == "stats":
            stats_type = (
                spec.get("type") or params.get("type") or "summary"
            ).lower()
            engine_name = {
                "describe":     "describe",
                "correlation":  "correlation",
                "value_counts": "value_counts",
                "summary":      "summary",
            }.get(stats_type, "summary")
            return {"operation": engine_name, "params": params,
                    "explanation": spec.get("explanation", "")}

        # ── Everything else passes through as-is ──────────────────────────
        return {
            "operation": operation,
            "params": params,
            "explanation": spec.get("explanation", ""),
        }
