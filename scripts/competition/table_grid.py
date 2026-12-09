"""HTML and JATS XML table grid expansion handling colspan and rowspan."""


def expand_table_grid(
    raw_rows: list[list[tuple[str, int, int]]],
    repeat_rowspan: bool = False,
    repeat_colspan: bool = False,
) -> list[list[str]]:
    """Expand (text, colspan, rowspan) cells into an aligned 2D string grid."""
    active_spans: dict[int, tuple[int, str]] = {}
    grid: list[list[str]] = []

    for raw_row in raw_rows:
        row_cells: list[str] = []
        col_idx = 0

        def _drain_active() -> None:
            nonlocal col_idx
            while col_idx in active_spans:
                rem, txt = active_spans[col_idx]
                row_cells.append(txt if repeat_rowspan else "")
                if rem <= 1:
                    del active_spans[col_idx]
                else:
                    active_spans[col_idx] = (rem - 1, txt)
                col_idx += 1

        for text, colspan, rowspan in raw_row:
            _drain_active()
            cspan = max(1, colspan)
            rspan = max(1, rowspan)
            for offset in range(cspan):
                cell_txt = text if (offset == 0 or repeat_colspan) else ""
                row_cells.append(cell_txt)
                if rspan > 1:
                    active_spans[col_idx] = (rspan - 1, cell_txt)
                col_idx += 1

        _drain_active()
        grid.append(row_cells)

    return grid


def join_col_header(headers: list[list[str]], col_idx: int) -> str:
    """Join multi-row header labels for a column while deduplicating consecutive repeats."""
    parts = [h[col_idx].strip() for h in headers if col_idx < len(h) and h[col_idx].strip()]
    deduped: list[str] = []
    for part in parts:
        if not deduped or deduped[-1] != part:
            deduped.append(part)
    return " / ".join(deduped)
