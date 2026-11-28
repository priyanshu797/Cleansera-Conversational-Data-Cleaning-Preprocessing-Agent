"""Validate and execute structured operation specs.

The executor is the single safe entry point for running an operation against the
working DataFrame (or a connected MySQL engine).  It:

1. Validates the spec (operation known, required params present, columns exist,
   type compatibility).
2. Dispatches to the analysis engine or, for SQL ``query`` ops, runs the query
   against the MySQL engine and loads the result into a DataFrame.
3. Packages the result in a normalised envelope consumed by the frontend and
   the visualization layer.
"""

import pandas as pd

from . import analysis_engine as engine
from .visualization import Visualizer


class OperationExecutor:
    """Validates and executes operation specs against a DataFrame / MySQL."""

    # Operations that mutate the working DataFrame.
    MUTATING = {
        "clean_duplicates", "clean_missing", "clean_types", "clean_whitespace",
        "clean_case", "clean_outliers", "clean_rename", "clean_drop_columns",
        "filter", "sort",
        # transforms
        "transform_replace", "transform_add_column", "transform_string",
        "transform_date_format", "transform_math",
        # excel ops that write new columns
        "excel_conditional", "excel_lookup", "excel_text", "excel_date",
    }
    TABLE_OPS  = {"aggregate", "pivot"}
    STATS_OPS  = {"describe", "correlation", "value_counts", "summary", "excel_formula"}
    SPECIAL    = {"visualize", "analyze", "query", "store_sql", "clarify", "message"}

    def __init__(self, visualizer=None):
        self.viz = visualizer or Visualizer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, spec, df, session=None):
        """Execute ``spec`` against ``df`` and return a result envelope.

        ``session`` (optional) carries the MySQL engine / source meta so that
        SQL ``query`` operations and analysis can run against the database.
        """
        if not isinstance(spec, dict):
            return self._envelope(success=False, summary="Invalid operation spec.")

        operation = spec.get("operation", "message")
        params = spec.get("params", {}) or {}
        explanation = spec.get("explanation", "")

        # Validate columns referenced by params where possible.
        validation = self._validate(operation, params, df)
        if validation is not None:
            envelope = validation
            envelope["explanation"] = explanation
            return envelope

        try:
            if operation in engine.OPERATIONS:
                return self._run_engine(operation, params, df, explanation, session)

            if operation == "visualize":
                return self._run_visualize(params, df, explanation)

            if operation == "analyze":
                return self._run_analyze(params, df, explanation, session)

            if operation == "query":
                return self._run_query(params, session, explanation)

            if operation == "store_sql":
                return self._run_store_sql(params, df, explanation)

            if operation == "clarify":
                return self._envelope(
                    result_type="clarify",
                    success=True,
                    summary=explanation,
                    message=params.get("question", params.get("content", "")),
                    explanation=explanation,
                )

            if operation == "message":
                return self._envelope(
                    result_type="message",
                    success=True,
                    summary=explanation,
                    message=params.get("content", ""),
                    explanation=explanation,
                )

            return self._envelope(
                success=False,
                summary=f"Unsupported operation: {operation!r}",
                explanation=explanation,
            )
        except Exception as exc:
            return self._envelope(
                success=False,
                summary=f"{operation} failed: {exc}",
                explanation=explanation,
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self, operation, params, df):
        """Return an error envelope if the spec is invalid, else None."""
        if operation in engine.OPERATIONS:
            # Column-presence checks are performed inside each engine function;
            # here we only sanity-check that required keys exist.
            required = {
                "clean_missing": ["strategy"],
                "clean_rename": ["mapping"],
                "clean_drop_columns": ["columns"],
                "filter": ["conditions"],
                "sort": ["columns"],
                "aggregate": ["group_by", "aggregations"],
                "pivot": ["index", "columns", "values"],
                "value_counts": ["column"],
            }.get(operation, [])
            missing = [k for k in required if k not in params]
            if missing:
                return self._envelope(
                    success=False,
                    summary=f"{operation} is missing required parameter(s): {', '.join(missing)}",
                )
        return None

    # ------------------------------------------------------------------
    # Engine-backed operations
    # ------------------------------------------------------------------

    def _run_engine(self, operation, params, df, explanation, session):
        result = engine.run_operation(operation, df, params)

        envelope = {
            "success": result["success"],
            "result_type": result["result_type"],
            "data_changed": result["data_changed"],
            "summary": result["summary"],
            "explanation": explanation,
            "meta": result["meta"],
        }

        if not result["success"]:
            return self._envelope(**envelope)

        # If the working df changed, attach the new df and updated profile.
        if result["data_changed"] and result["df"] is not None:
            envelope["df"] = result["df"]

        # Table-producing operations (aggregate/pivot) carry an auxiliary table_df.
        table_df = result.get("table_df")
        if table_df is not None:
            from .utils import safe_to_records
            envelope["table"] = safe_to_records(table_df, limit=100)
            envelope["table_columns"] = table_df.columns.tolist()
            envelope["table_rows"] = int(len(table_df))

        # Statistics payload.
        if result["result_type"] == "stats":
            envelope["stats"] = result.get("stats")

        # Auto-generate charts from suggestions.
        charts = []
        for suggestion in result.get("suggested_charts", []):
            target = table_df if table_df is not None else (result["df"] if result["data_changed"] else df)
            try:
                fig_json = self.viz.build_from_suggestion(suggestion, target)
                if fig_json:
                    charts.append({"chart": fig_json, "title": suggestion.get("title", "")})
            except Exception:
                pass
        envelope["charts"] = charts

        return envelope

    # ------------------------------------------------------------------
    # Visualize
    # ------------------------------------------------------------------

    def _run_visualize(self, params, df, explanation):
        chart_type = params.get("chart_type", "bar")
        try:
            fig_json = self.viz.build(
                chart_type=chart_type,
                df=df,
                x=params.get("x"),
                y=params.get("y"),
                color=params.get("color"),
                size=params.get("size"),
                title=params.get("title", f"{chart_type.title()} chart"),
                nbins=params.get("nbins"),
            )
        except Exception as exc:
            return self._envelope(success=False, summary=f"Visualization failed: {exc}",
                                   explanation=explanation)
        return self._envelope(
            result_type="chart",
            success=True,
            summary=f"Generated a {chart_type} chart.",
            explanation=explanation,
            charts=[{"chart": fig_json, "title": params.get("title", chart_type)}],
        )

    # ------------------------------------------------------------------
    # Analyze (automated analytical pass)
    # ------------------------------------------------------------------

    def _run_analyze(self, params, df, explanation, session):
        """Run an automated analytical pass: profile + stats + suggested charts + summary."""
        from .utils import get_data_profile, safe_to_records

        profile = get_data_profile(df)
        summary_result = engine.run_operation("summary", df, {"columns": params.get("columns", [])})
        stats = summary_result.get("stats", {}) if summary_result["success"] else {}

        charts = []
        for suggestion in summary_result.get("suggested_charts", []):
            try:
                fig_json = self.viz.build_from_suggestion(suggestion, df)
                if fig_json:
                    charts.append({"chart": fig_json, "title": suggestion.get("title", "")})
            except Exception:
                pass

        return self._envelope(
            result_type="analysis",
            success=True,
            summary=f"Automated analysis complete: {len(df)} rows, {len(df.columns)} columns.",
            explanation=explanation or "Automated analytical pass",
            profile=profile,
            stats=stats,
            charts=charts,
            table=safe_to_records(df, limit=50),
            table_columns=df.columns.tolist(),
            table_rows=int(len(df)),
        )

    # ------------------------------------------------------------------
    # Store to SQL database
    # ------------------------------------------------------------------

    def _run_store_sql(self, params, df, explanation):
        """Write the current DataFrame to a SQL database table.

        Supports SQLite (file-based, zero config) and MySQL/PostgreSQL.

        params:
            db_type:     "sqlite" | "mysql" | "postgresql"
            table:       str   — target table name
            if_exists:   "replace" | "append" | "fail"  (default: replace)
            sqlite_path: str   — file path for SQLite  (default: "cleansera_data.db")
            host / port / user / password / database  — for MySQL/PostgreSQL
        """
        db_type   = (params.get("db_type") or "sqlite").lower()
        table     = params.get("table") or "cleansera_export"
        if_exists = params.get("if_exists", "replace")
        if if_exists not in ("replace", "append", "fail"):
            if_exists = "replace"

        try:
            from sqlalchemy import create_engine as _ce

            if db_type == "sqlite":
                path       = params.get("sqlite_path") or "cleansera_data.db"
                engine_url = f"sqlite:///{path}"
                desc       = f"SQLite file '{path}', table '{table}'"
            elif db_type == "mysql":
                host     = params.get("host", "localhost")
                port     = params.get("port", 3306)
                user     = params.get("user", "root")
                password = params.get("password", "")
                database = params.get("database", "cleansera")
                engine_url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
                desc       = f"MySQL {host}/{database}, table '{table}'"
            elif db_type == "postgresql":
                host     = params.get("host", "localhost")
                port     = params.get("port", 5432)
                user     = params.get("user", "postgres")
                password = params.get("password", "")
                database = params.get("database", "cleansera")
                engine_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
                desc       = f"PostgreSQL {host}/{database}, table '{table}'"
            else:
                return self._envelope(
                    success=False,
                    summary=f"Unknown db_type '{db_type}'. Use sqlite, mysql, or postgresql.",
                    explanation=explanation,
                )

            sql_engine = _ce(engine_url, future=True)

            # Write with pandas — this handles all type mapping automatically.
            with sql_engine.connect() as conn:
                df.to_sql(table, con=conn, if_exists=if_exists, index=False)

            return self._envelope(
                result_type="message",
                success=True,
                summary=(
                    f"Dataset saved to {desc}. "
                    f"{len(df):,} rows × {len(df.columns)} columns written "
                    f"(if_exists='{if_exists}')."
                ),
                explanation=explanation,
            )

        except ImportError as e:
            missing_pkg = "psycopg2" if db_type == "postgresql" else "pymysql"
            return self._envelope(
                success=False,
                summary=(
                    f"Missing package for {db_type}: install with "
                    f"'pip install {missing_pkg}'.\nError: {e}"
                ),
                explanation=explanation,
            )
        except Exception as exc:
            return self._envelope(
                success=False,
                summary=f"store_sql failed: {exc}",
                explanation=explanation,
            )

    # ------------------------------------------------------------------
    # SQL query (MySQL)
    # ------------------------------------------------------------------

    def _run_query(self, params, session, explanation):
        sql = params.get("query")
        engine_obj = (session or {}).get("mysql_engine")
        if not sql:
            return self._envelope(success=False, summary="query: no SQL provided",
                                  explanation=explanation)
        if engine_obj is None:
            return self._envelope(success=False,
                                   summary="query: no MySQL connection is active for this session.",
                                   explanation=explanation)
        try:
            from sqlalchemy import text
            with engine_obj.connect() as conn:
                result_df = pd.read_sql(text(sql), conn)
        except Exception as exc:
            return self._envelope(success=False, summary=f"SQL query failed: {exc}",
                                  explanation=explanation)

        from .utils import safe_to_records, get_data_profile
        return self._envelope(
            result_type="table",
            success=True,
            summary=f"SQL query returned {len(result_df)} rows.",
            explanation=explanation,
            table=safe_to_records(result_df, limit=100),
            table_columns=result_df.columns.tolist(),
            table_rows=int(len(result_df)),
            profile=get_data_profile(result_df),
        )

    # ------------------------------------------------------------------
    # Envelope helper
    # ------------------------------------------------------------------

    def _envelope(self, **kwargs):
        base = {
            "success": True,
            "result_type": "message",
            "data_changed": False,
            "df": None,
            "summary": "",
            "explanation": "",
            "meta": {},
            "message": "",
            "charts": [],
            "stats": None,
            "table": None,
            "table_columns": None,
            "table_rows": None,
            "profile": None,
        }
        base.update(kwargs)
        return base
