"""Auto-generation of charts and analytical summaries.

The visualizer turns structured operation results into Plotly figures (returned
as JSON for the frontend) and composes short human-readable summaries.  It also
exposes ``build_from_suggestion`` so the executor can render the per-operation
chart suggestions produced by the analysis engine.
"""

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class Visualizer:
    """Build Plotly figures from data and structured chart suggestions."""

    SUPPORTED = {
        "bar", "pie", "histogram", "line", "scatter", "bubble",
        "box", "heatmap", "area", "violin", "treemap",
    }

    # ------------------------------------------------------------------
    # Chart building from explicit parameters
    # ------------------------------------------------------------------

    def build(self, chart_type, df, x=None, y=None, color=None, size=None,
              title="", nbins=None):
        """Build a Plotly figure and return its JSON representation."""
        chart_type = (chart_type or "bar").lower()
        if chart_type not in self.SUPPORTED:
            raise ValueError(f"Unsupported chart type: {chart_type!r}")

        fig = self._dispatch(chart_type, df, x, y, color, size, title, nbins)
        fig = self._style(fig)
        return json.loads(fig.to_json())

    def build_from_suggestion(self, suggestion, df):
        """Render a chart hint produced by an analysis-engine operation.

        ``suggestion`` may reference a heatmap with no axes (correlation /
        pivot) in which case ``df`` is expected to already be the matrix or
        the engine-supplied ``table_df``.
        """
        chart_type = suggestion.get("chart_type", "bar")
        x = suggestion.get("x")
        y = suggestion.get("y")
        color = suggestion.get("color")
        title = suggestion.get("title", chart_type)

        if chart_type == "heatmap" and x is None and y is None:
            # Correlation / pivot matrix already passed as df.
            return self._matrix_heatmap(df, title)

        return self.build(chart_type, df, x=x, y=y, color=color,
                          title=title, nbins=suggestion.get("nbins"))

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, chart_type, df, x, y, color, size, title, nbins):
        # Validate column references.
        for col in (x, y, color, size):
            if col is not None and col not in df.columns:
                raise ValueError(f"Column {col!r} not found in data")

        if chart_type == "bar":
            return px.bar(df, x=x, y=y, color=color, title=title)
        if chart_type == "pie":
            names = x or df.columns[0]
            values = y or (df.columns[1] if len(df.columns) > 1 else None)
            return px.pie(df, names=names, values=values, title=title)
        if chart_type == "histogram":
            return px.histogram(df, x=x, color=color, nbins=nbins, title=title)
        if chart_type == "line":
            return px.line(df, x=x, y=y, color=color, title=title)
        if chart_type == "scatter":
            return px.scatter(df, x=x, y=y, color=color, title=title)
        if chart_type == "bubble":
            return px.scatter(df, x=x, y=y, color=color, size=size, title=title)
        if chart_type == "box":
            return px.box(df, x=x, y=y, color=color, title=title)
        if chart_type == "area":
            return px.area(df, x=x, y=y, color=color, title=title)
        if chart_type == "violin":
            return px.violin(df, x=x, y=y, color=color, box=True, title=title)
        if chart_type == "treemap":
            path = [x] if x else [df.columns[0]]
            return px.treemap(df, path=path, values=y, title=title)
        if chart_type == "heatmap":
            if x and y:
                # Pivot a wide table by x/y if provided.
                pivot = df.pivot_table(index=x, columns=y, values=color, aggfunc="mean")
                return px.imshow(pivot, title=title, aspect="auto")
            return self._matrix_heatmap(df, title)
        raise ValueError(f"Unsupported chart type: {chart_type!r}")

    def _matrix_heatmap(self, df, title):
        """Render a numeric matrix (correlation / pivot) as a heatmap."""
        # If df looks like a labelled matrix (index + numeric), use it directly.
        if isinstance(df, pd.DataFrame) and df.select_dtypes(include=[np.number]).shape[1] > 0:
            numeric = df.select_dtypes(include=[np.number])
            # If there's a non-numeric leading column (e.g. reset_index 'column'),
            # drop it for the matrix.
            labels = numeric.columns.tolist()
            return px.imshow(numeric, x=labels, y=labels, title=title,
                             aspect="auto", color_continuous_scale="RdBu_r")
        return go.Figure()

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------

    def _style(self, fig):
        """Apply a consistent dark theme that matches the frontend."""
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
            font=dict(color="#e5e7eb", family="Inter, sans-serif"),
            margin=dict(l=40, r=20, t=60, b=40),
        )
        return fig

    # ------------------------------------------------------------------
    # Analytical summary composition
    # ------------------------------------------------------------------

    def summarize(self, envelope, profile=None):
        """Compose a short human-readable summary from a result envelope.

        This is used after execution to give the user a narrative description
        of what happened, suitable for display in the chat.
        """
        parts = []
        if envelope.get("explanation"):
            parts.append(envelope["explanation"])
        if envelope.get("summary"):
            parts.append(envelope["summary"])

        result_type = envelope.get("result_type")
        if result_type == "stats" and envelope.get("stats"):
            stats = envelope["stats"]
            if isinstance(stats, dict) and "rows" in stats:
                # summary() payload
                parts.append(
                    f"{stats.get('rows')} rows, {stats.get('columns')} columns, "
                    f"{stats.get('missing_total')} missing cells, "
                    f"{stats.get('duplicate_rows')} duplicate rows."
                )
            elif isinstance(stats, list):
                parts.append(f"{len(stats)} statistical records returned.")
        if envelope.get("table_rows") is not None:
            parts.append(f"{envelope['table_rows']} rows in result table.")
        if envelope.get("charts"):
            parts.append(f"{len(envelope['charts'])} chart(s) generated.")

        return " ".join(parts) if parts else "Done."
