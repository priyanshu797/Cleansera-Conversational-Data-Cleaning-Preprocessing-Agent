"""Interview Question Engine.

Analyses a pandas DataFrame and generates graded, real-world data-engineering
interview questions drawn from the actual dataset values.

Every question category maps to a real skill interviewers test:

  Level 1 — Junior     : SQL basics, data types, NULL handling
  Level 2 — Mid        : aggregation, joins, window functions, cleaning
  Level 3 — Senior     : pipeline design, performance, schema evolution
  Level 4 — Lead/Arch  : data modelling, SLA, governance, system design

The engine works without an LLM — all questions are generated from
deterministic dataset introspection.  When a Groq client is supplied,
it also generates 3 "advanced scenario" questions using the LLM.
"""

import json
import math
import numpy as np
import pandas as pd

from .utils import get_data_profile, json_safe


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_interview_questions(df: pd.DataFrame, groq_call=None):
    """Return a list of interview question objects from the dataset.

    Each object:
        {
          "id":        int,
          "level":     "Junior" | "Mid" | "Senior" | "Lead",
          "category":  str,
          "question":  str,
          "hint":      str,
          "answer":    str,
          "data_ref":  str   (which column / value this came from)
        }
    """
    profile = get_data_profile(df)
    questions = []
    qid = [1]   # mutable counter inside nested helpers

    def q(level, category, question, hint, answer, data_ref=""):
        questions.append({
            "id":        qid[0],
            "level":     level,
            "category":  category,
            "question":  question,
            "hint":      hint,
            "answer":    answer,
            "data_ref":  data_ref,
        })
        qid[0] += 1

    cols          = profile["columns"]
    num_cols      = profile["numeric_columns"]
    cat_cols      = profile["categorical_columns"]
    dt_cols       = profile["datetime_columns"]
    missing       = profile["missing_values"]
    dtypes        = profile["dtypes"]
    rows          = profile["rows"]
    total_missing = sum(missing.values())
    dup_count     = int(df.duplicated().sum())

    # ── LEVEL 1 — JUNIOR ────────────────────────────────────────────────────

    q("Junior", "Data Types",
      f"This dataset has {len(cols)} columns. What data type would you assign to each "
      f"in a SQL table? List at least 3 columns and justify your choices.",
      "Think VARCHAR vs INT vs DATE vs DECIMAL. Consider precision requirements.",
      _dtype_answer(cols, dtypes),
      "All columns")

    if total_missing > 0:
        col_with_null = max(missing, key=missing.get)
        null_count    = missing[col_with_null]
        q("Junior", "NULL Handling",
          f"Column '{col_with_null}' has {null_count} NULL values out of {rows} rows "
          f"({null_count/rows*100:.1f}%). Write a SQL query to find all rows where "
          f"'{col_with_null}' IS NULL.",
          "Use IS NULL, not = NULL. NULLs are never equal to anything.",
          f"SELECT * FROM transactions WHERE `{col_with_null}` IS NULL;",
          col_with_null)

    if num_cols:
        col = num_cols[0]
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        q("Junior", "Basic SQL",
          f"Write a SQL query to return all rows where `{col}` is between "
          f"{col_min:.0f} and {col_max:.0f}, ordered by `{col}` descending. "
          f"Limit to 10 rows.",
          "Use BETWEEN, ORDER BY, and LIMIT.",
          f"SELECT * FROM transactions\nWHERE `{col}` BETWEEN {col_min:.0f} AND {col_max:.0f}\n"
          f"ORDER BY `{col}` DESC\nLIMIT 10;",
          col)

    if cat_cols:
        col = cat_cols[0]
        vc  = df[col].value_counts(dropna=True)
        top = vc.index[0] if len(vc) > 0 else "Unknown"
        q("Junior", "Filtering & WHERE",
          f"Write a SQL query to count how many records belong to "
          f"the '{top}' {col}.",
          "Use COUNT(*) with WHERE or GROUP BY + HAVING.",
          f"SELECT COUNT(*) AS total\nFROM transactions\nWHERE `{col}` = '{top}';",
          col)

    q("Junior", "Data Profiling",
      f"You receive this CSV file ({rows} rows, {len(cols)} columns). "
      f"What are the first 5 steps you take before writing any pipeline?",
      "Think: shape, dtypes, nulls, duplicates, value ranges, referential checks.",
      "1) df.shape / df.dtypes  2) df.isnull().sum()  3) df.duplicated().sum()  "
      "4) df.describe() for numeric ranges  5) value_counts() on categoricals to find "
      "unexpected values or encoding issues.",
      "Full dataset")

    # ── LEVEL 2 — MID ───────────────────────────────────────────────────────

    if cat_cols and num_cols:
        gby   = cat_cols[0]
        agg   = num_cols[-1]
        gvals = df.groupby(gby)[agg].agg(["sum","mean","count"]).reset_index()
        top_g = str(gvals.loc[gvals["sum"].idxmax(), gby])
        top_v = float(gvals["sum"].max())
        q("Mid", "GROUP BY & Aggregation",
          f"Write a SQL query to calculate the total, average, and count of "
          f"`{agg}` grouped by `{gby}`, ordered by total descending.",
          "Use SUM(), AVG(), COUNT(), GROUP BY, ORDER BY.",
          f"SELECT `{gby}`,\n  SUM(`{agg}`)   AS total_{agg.replace(' ','_')},\n"
          f"  AVG(`{agg}`)   AS avg_{agg.replace(' ','_')},\n"
          f"  COUNT(*)       AS record_count\nFROM transactions\nGROUP BY `{gby}`\n"
          f"ORDER BY total_{agg.replace(' ','_')} DESC;\n\n"
          f"-- From this dataset: '{top_g}' has the highest total ({top_v:,.0f}).",
          f"{gby} × {agg}")

    if total_missing > 0:
        strategies = {
            "drop":        "Drop rows — safe only when < 5% missing and rows are independent.",
            "mean/median": "Fill numeric with mean/median — avoids bias for MAR data.",
            "forward-fill":"Forward-fill — correct for time-series where previous value persists.",
            "mode":        "Fill categorical with mode — simple but can skew distributions.",
            "flag + fill": "Add a boolean 'was_null' column then fill — preserves information.",
        }
        q("Mid", "Missing Data Strategy",
          f"The dataset has {total_missing} missing values. Describe 3 different "
          f"imputation strategies and when you would choose each.",
          "Consider the missing mechanism: MCAR, MAR, MNAR.",
          "\n".join(f"• {k}: {v}" for k, v in strategies.items()),
          "Missing values across columns")

    if dup_count == 0:
        q("Mid", "Deduplication",
          "This dataset has no exact duplicates. However in production a retail "
          "transactions table often gets duplicate events due to network retries. "
          "Design a deduplication strategy for a streaming pipeline.",
          "Think idempotency keys, upsert (INSERT … ON CONFLICT), window dedup.",
          "1) Add a composite unique key (transaction_id + timestamp).\n"
          "2) Use MERGE / UPSERT in the target table.\n"
          "3) In Spark Structured Streaming: dropDuplicates(['transaction_id'], "
          "withWatermark on event_time).\n"
          "4) In Kafka: use exactly-once semantics + idempotent producer.",
          "Transaction ID")

    if dt_cols or any("date" in c.lower() or "time" in c.lower() for c in cols):
        date_col = dt_cols[0] if dt_cols else next(c for c in cols if "date" in c.lower() or "time" in c.lower())
        q("Mid", "Date/Time Engineering",
          f"Column '{date_col}' stores dates. Write SQL to extract year, month, "
          f"and day-of-week, and calculate a 7-day rolling average of "
          f"`{num_cols[-1] if num_cols else 'amount'}` per day.",
          "Use EXTRACT / DATE_PART, and a window function with ROWS BETWEEN.",
          f"SELECT\n  DATE(`{date_col}`) AS txn_date,\n"
          f"  YEAR(`{date_col}`) AS yr,\n  MONTH(`{date_col}`) AS mo,\n"
          f"  DAYOFWEEK(`{date_col}`) AS dow,\n"
          f"  AVG(`{num_cols[-1] if num_cols else 'amount'}`)"
          f" OVER (ORDER BY DATE(`{date_col}`) "
          f"ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d_avg\n"
          f"FROM transactions;",
          date_col)

    if len(num_cols) >= 2:
        c1, c2 = num_cols[0], num_cols[1]
        corr = float(df[[c1, c2]].corr().iloc[0, 1])
        q("Mid", "Statistical Analysis",
          f"The Pearson correlation between `{c1}` and `{c2}` in this dataset is "
          f"{corr:.3f}. What does this mean practically, and what further tests "
          f"would you run before using this in a model?",
          "Correlation ≠ causation. Think VIF, scatter plot, p-value, non-linearity.",
          f"Correlation = {corr:.3f} ({'positive' if corr > 0 else 'negative'}, "
          f"{'strong' if abs(corr) > 0.7 else 'moderate' if abs(corr) > 0.4 else 'weak'}).\n"
          "Next steps:\n1) Scatter plot to check for non-linearity.\n"
          "2) Spearman rank correlation for ordinal data.\n"
          "3) Check for outlier influence (remove extremes, recalculate).\n"
          "4) p-value test for significance.\n5) VIF if used in multivariate model.",
          f"{c1} × {c2}")

    q("Mid", "Window Functions",
      f"Write a SQL query using window functions to rank each "
      f"{'`' + cat_cols[0] + '`' if cat_cols else 'category'} "
      f"by total `{num_cols[-1] if num_cols else 'amount'}` and assign "
      f"dense rank, percent rank, and cumulative sum.",
      "Use DENSE_RANK(), PERCENT_RANK(), SUM() OVER (ORDER BY ...).",
      f"SELECT\n  `{'` , `'.join(cat_cols[:1] + num_cols[-1:])}`,\n"
      f"  DENSE_RANK()    OVER (ORDER BY `{num_cols[-1] if num_cols else 'amount'}` DESC) AS rnk,\n"
      f"  PERCENT_RANK()  OVER (ORDER BY `{num_cols[-1] if num_cols else 'amount'}` DESC) AS pct_rnk,\n"
      f"  SUM(`{num_cols[-1] if num_cols else 'amount'}`)"
      f" OVER (ORDER BY `{num_cols[-1] if num_cols else 'amount'}` DESC "
      f"ROWS UNBOUNDED PRECEDING) AS cum_sum\nFROM transactions;",
      "Window functions")

    # ── LEVEL 3 — SENIOR ────────────────────────────────────────────────────

    q("Senior", "Pipeline Design",
      f"Design an end-to-end data pipeline for this retail transactions dataset. "
      f"Source is a CSV landing every 15 minutes ({rows} rows/batch). "
      f"The business needs near-real-time dashboards and a daily ML training set.",
      "Think: ingest → validate → clean → transform → serve. Mention CDC, SLA, idempotency.",
      "Ingest: S3/GCS + event trigger (Lambda/Cloud Function).\n"
      "Validate: Great Expectations or custom schema checks (nulls, ranges, referential integrity).\n"
      "Clean: PySpark / dbt for NULL imputation, dedup, type casting.\n"
      "Transform: dbt models → fact_transactions + dim_customer + dim_product.\n"
      "Serve: Redshift/BigQuery for dashboards (Tableau/Looker), "
      "feature store (Feast) for ML.\n"
      "Orchestrate: Airflow DAG or Prefect flow with retry + alerting.",
      "Full pipeline")

    q("Senior", "Schema Evolution",
      f"A new field `discount_pct` is added to the source CSV next month. "
      f"Your pipeline currently expects exactly {len(cols)} columns. "
      f"How do you handle backward-compatible schema evolution?",
      "Think: schema registry, ALTER TABLE ADD COLUMN, Avro/Parquet schema evolution.",
      "1) Use schema-on-read (Parquet/Delta Lake) — new columns default to NULL.\n"
      "2) Register schema in Confluent Schema Registry / AWS Glue Catalog.\n"
      "3) ALTER TABLE ADD COLUMN discount_pct DECIMAL(5,2) DEFAULT NULL in DWH.\n"
      "4) dbt: add column to staging model, run with --full-refresh if needed.\n"
      "5) Bump schema version; ensure consumers handle missing fields gracefully.",
      "Schema change")

    if cat_cols and num_cols:
        q("Senior", "Partitioning & Indexing",
          f"The transactions table will grow to 500M rows. "
          f"Column `{cat_cols[0]}` has {df[cat_cols[0]].nunique()} distinct values "
          f"and `{num_cols[-1]}` ranges from "
          f"{df[num_cols[-1]].min()} to {df[num_cols[-1]].max()}. "
          f"Design a partitioning + indexing strategy.",
          "Consider partition pruning, cardinality, query patterns, clustering keys.",
          f"Partition by: date column (month-level) — high cardinality, range queries.\n"
          f"Cluster/sort key: `{cat_cols[0]}` — frequently used in GROUP BY/WHERE.\n"
          f"Index: composite ({cat_cols[0]}, date) for dashboard queries.\n"
          f"Avoid partitioning on `{cat_cols[0]}` alone ({df[cat_cols[0]].nunique()} values "
          f"→ too many small partitions).\n"
          f"In BigQuery: PARTITION BY DATE(txn_date) CLUSTER BY {cat_cols[0]}.\n"
          f"In Redshift: DISTKEY({cat_cols[0]}) SORTKEY(txn_date, {cat_cols[0]}).",
          f"{cat_cols[0]}, {num_cols[-1]}")

    q("Senior", "Data Quality & SLA",
      "Define a data quality framework for this pipeline. What checks run at "
      "each stage and what happens when they fail?",
      "Think: completeness, accuracy, consistency, timeliness, uniqueness.",
      "Checks by dimension:\n"
      f"• Completeness: NULL% per column < 1% threshold (currently "
      f"{total_missing}/{rows*len(cols)} = {total_missing/(rows*len(cols))*100:.2f}%).\n"
      "• Accuracy: Total Amount = Quantity × Price per Unit (referential check).\n"
      "• Uniqueness: Transaction ID distinct count = row count.\n"
      "• Timeliness: batch arrival within 15 min SLA; alert if > 20 min.\n"
      "• Consistency: Category values in allowed list; Age between 18–120.\n"
      "On failure: quarantine bad rows to error table, alert on-call, "
      "continue pipeline with clean rows (don't fail the whole batch).",
      "Data quality")

    q("Senior", "Slowly Changing Dimensions",
      "Customer ages in this dataset are point-in-time values. "
      "If customer demographics change over time (address, age bracket), "
      "how do you model this in your data warehouse?",
      "SCD Type 1 vs 2 vs 4. Think audit trail, current_flag, effective dates.",
      "Use SCD Type 2:\n"
      "  customer_id | name | age | effective_start | effective_end | is_current\n"
      "On update: SET is_current=FALSE, effective_end=today WHERE customer_id=X AND is_current=TRUE\n"
      "           INSERT new row with effective_start=today, is_current=TRUE.\n"
      "Query current state: WHERE is_current = TRUE.\n"
      "Query historical: WHERE effective_start <= event_date < effective_end.",
      "Customer ID, Age")

    # ── LEVEL 4 — LEAD / ARCH ───────────────────────────────────────────────

    q("Lead", "Data Modelling",
      f"Model this retail dataset as a star schema for a DWH. "
      f"Define fact and dimension tables with grain, keys, and measures.",
      "Identify the fact grain first, then denormalise dimensions.",
      "Fact table — fact_transactions:\n"
      "  transaction_id (PK), date_key (FK), customer_key (FK), product_key (FK),\n"
      "  quantity, price_per_unit, total_amount\n\n"
      "Dim tables:\n"
      "  dim_date: date_key, date, year, month, quarter, day_of_week, is_weekend\n"
      "  dim_customer: customer_key, customer_id, gender, age, age_bracket\n"
      "  dim_product: product_key, category, subcategory, unit_price_band\n\n"
      "Grain: one row per transaction.\n"
      "Avoid storing derived measures (total_amount = qty * price) — recalculate at query time.",
      "Full schema")

    q("Lead", "Streaming vs Batch",
      f"The business wants real-time fraud detection on these {rows} transactions/batch. "
      f"Compare Lambda, Kappa, and pure-streaming architectures for this use case.",
      "Think latency SLA, complexity, cost, consistency between batch and stream.",
      "Lambda: batch layer (Spark) + speed layer (Flink/Kafka Streams) + serving layer.\n"
      "  Pro: mature, accurate batch; Con: two codebases to maintain.\n\n"
      "Kappa: streaming-only (Kafka + Flink), replay for reprocessing.\n"
      "  Pro: single codebase; Con: reprocessing is expensive.\n\n"
      "For fraud detection: Kappa preferred — sub-second latency required.\n"
      "Use Kafka → Flink (feature extraction, model scoring) → alert topic.\n"
      "Batch job runs nightly to retrain model on historical data.",
      "Architecture")

    q("Lead", "Governance & Lineage",
      "A GDPR request comes in to delete all data for CUST001. "
      "How do you handle the right-to-erasure in a data lake / DWH?",
      "Think: data catalogue, lineage graph, tombstone records, derived data.",
      "1) Query data catalogue (DataHub/Atlas) to find all tables referencing CUST001.\n"
      "2) Delete from raw layer (S3: S3 Batch Operations Object Tagging + lifecycle).\n"
      "3) UPDATE DWH: anonymise PII columns (name='REDACTED', age=NULL) rather than DELETE\n"
      "   to preserve aggregate metrics.\n"
      "4) Tombstone record in Kafka so downstream consumers re-process.\n"
      "5) Trigger re-aggregation of any pre-computed summaries that included CUST001.\n"
      "6) Log deletion with timestamp, requester, and affected tables for audit.",
      "Customer ID, PII")

    q("Lead", "Cost Optimisation",
      f"Your Redshift cluster is scanning the full {rows}-row transactions table "
      f"for every dashboard query. Queries take 45 seconds. How do you reduce this to < 2s?",
      "Think: materialised views, result caching, Spectrum, compression, VACUUM.",
      "1) DISTKEY / SORTKEY: SORTKEY(txn_date, category) aligns with common filters.\n"
      "2) Materialised views: pre-aggregate daily/weekly summaries refreshed nightly.\n"
      "3) Result caching: Redshift caches identical queries for up to 24h.\n"
      "4) Column compression: ENCODE AZ64 on numerics, LZO on strings.\n"
      "5) VACUUM + ANALYZE after bulk loads to update statistics.\n"
      "6) Move cold data (> 1 year) to S3 + Redshift Spectrum.\n"
      "7) Query rewriting: avoid SELECT *, push filters before joins.",
      "Performance")

    # ── LLM SCENARIO QUESTIONS (if available) ───────────────────────────────

    if groq_call:
        try:
            llm_qs = _generate_llm_questions(df, profile, groq_call)
            for lq in llm_qs:
                lq["id"] = qid[0]
                questions.append(lq)
                qid[0] += 1
        except Exception:
            pass   # LLM questions are bonus — never block the response

    return questions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dtype_answer(cols, dtypes):
    rows = []
    sql_map = {
        "int64":          "INT / BIGINT",
        "float64":        "DECIMAL(18,4) or FLOAT",
        "object":         "VARCHAR(255)",
        "bool":           "BOOLEAN / TINYINT(1)",
        "datetime64[ns]": "DATETIME / TIMESTAMP",
        "category":       "VARCHAR(100) with CHECK constraint",
    }
    for col in cols[:6]:
        dt  = dtypes.get(col, "object")
        sql = sql_map.get(dt, "VARCHAR(255)")
        rows.append(f"  `{col}`: {dt} → SQL {sql}")
    return "\n".join(rows)


def _generate_llm_questions(df, profile, groq_call):
    """Ask the LLM to generate 3 advanced scenario questions from actual data."""
    sample = df.head(5).to_string(index=False)
    prompt = f"""You are a senior data engineering interviewer. Based on this REAL retail dataset, 
generate exactly 3 advanced interview scenario questions. 

Dataset facts:
- {profile['rows']} rows, columns: {profile['columns']}
- Numeric: {profile['numeric_columns']}
- Categorical: {profile['categorical_columns']}  
- Missing values: {profile['missing_values']}
- Sample data:
{sample}

Return a JSON array of exactly 3 objects, each with these fields:
  "level": "Senior" or "Lead"
  "category": short label (e.g. "Pipeline Failure Recovery")
  "question": a realistic scenario question using ACTUAL column names and values from the data above
  "hint": one-line interviewer hint
  "answer": detailed model answer (4-6 bullet points)
  "data_ref": which columns/values this question is based on

Questions must reference REAL values from the dataset (actual column names, actual numbers).
Return ONLY the JSON array, no markdown."""

    raw  = groq_call(prompt)
    raw  = raw.replace("```json", "").replace("```", "").strip()
    # Find the JSON array
    start = raw.find("[")
    end   = raw.rfind("]") + 1
    if start == -1 or end == 0:
        return []
    parsed = json.loads(raw[start:end])
    # Validate shape
    result = []
    for item in parsed[:3]:
        if isinstance(item, dict) and "question" in item:
            item.setdefault("level",    "Senior")
            item.setdefault("category", "Scenario")
            item.setdefault("hint",     "")
            item.setdefault("answer",   "")
            item.setdefault("data_ref", "")
            result.append(item)
    return result
