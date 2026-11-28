"""Cleansera Analysis Engine.

A reusable, modular data-analysis pipeline:

    source -> profile -> parse(NL) -> validate -> execute -> visualize

Modules
-------
utils               Shared helpers: data profiling, JSON-serialisation, safe parsing.
data_sources        Automated data loading: file / URL / API / MySQL.
                    Supports CSV, Excel (with sheet selection), JSON, Parquet, XML,
                    TSV, TXT, PDF, Word (.docx).
analysis_engine     Reusable cleaning / filtering / aggregation / statistics functions.
operation_parser    Natural-language -> structured operation spec (Groq LLM).
operation_executor  Schema validation + safe execution against Pandas or MySQL.
visualization       Auto-generate charts, tables and analytical summaries.
interview_engine    Data-engineering interview question generator (uses actual dataset values).
report_engine       Business report builder (Excel, PDF, CSV exports).
"""

from .utils import get_data_profile, safe_to_records, parse_json_response
from .data_sources import (
    auto_source,
    load_from_file,
    load_from_url,
    load_from_api,
    load_from_mysql,
    get_excel_sheets,
    load_excel_sheet,
)
from .operation_parser import OperationParser
from .operation_executor import OperationExecutor
from .visualization import Visualizer
from .interview_engine import generate_interview_questions
from .report_engine import build_excel_report, build_pdf_report, build_csv_report
from .analysis_engine import (
    is_identifier_column,
    analytic_numeric_columns,
    analytic_categorical_columns,
    analytic_datetime_columns,
)

__all__ = [
    # utils
    "get_data_profile",
    "safe_to_records",
    "parse_json_response",
    # data sources
    "auto_source",
    "load_from_file",
    "load_from_url",
    "load_from_api",
    "load_from_mysql",
    "get_excel_sheets",
    "load_excel_sheet",
    # engine
    "OperationParser",
    "OperationExecutor",
    "Visualizer",
    # interview
    "generate_interview_questions",
    # reports
    "build_excel_report",
    "build_pdf_report",
    "build_csv_report",
]
