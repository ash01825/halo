"""Four realistic prompt wrappers for SEC filings and PMC clinical trials."""

from scripts.competition.table_grid import join_col_header

WRAPPERS = (
    "markdown_table",
    "plain_text_table",
    "pure_prose",
    "mixed_table_narrative",
)


def _trim_empty_columns(headers: list[list[str]], rows: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    all_rows = headers + rows
    if not all_rows:
        return headers, rows
    max_cols = max(len(r) for r in all_rows)
    keep_cols = [c for c in range(max_cols) if any(c < len(r) and r[c].strip() for r in all_rows)]
    if not keep_cols:
        return headers, rows
    return (
        [[r[c] if c < len(r) else "" for c in keep_cols] for r in headers],
        [[r[c] if c < len(r) else "" for c in keep_cols] for r in rows],
    )


def _format_markdown_table(headers: list[list[str]], rows: list[list[str]]) -> str:
    headers, rows = _trim_empty_columns(headers, rows)
    if not headers and not rows:
        return ""
    ncols = max([len(r) for r in headers + rows], default=0)
    if ncols == 0:
        return ""
    col_labels = [join_col_header(headers, c) or f"Col {c + 1}" for c in range(ncols)] if headers else [
        f"Col {c + 1}" for c in range(ncols)
    ]
    lines = ["| " + " | ".join(col_labels) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(r[c].strip() if c < len(r) else "" for c in range(ncols)) + " |")
    return "\n".join(lines)


def _format_plain_text_table(headers: list[list[str]], rows: list[list[str]]) -> str:
    headers, rows = _trim_empty_columns(headers, rows)
    all_rows = headers + rows
    if not all_rows:
        return ""
    ncols = max(len(r) for r in all_rows)
    widths = [min(max(max((len(r[c].strip()) if c < len(r) else 0) for r in all_rows), 3), 48) for c in range(ncols)]
    lines: list[str] = []
    for idx, r in enumerate(all_rows):
        formatted = [
            (r[c].strip() if c < len(r) else "").ljust(widths[c])
            if c == 0
            else (r[c].strip() if c < len(r) else "").rjust(widths[c])
            for c in range(ncols)
        ]
        lines.append("  ".join(formatted).rstrip())
        if headers and idx == len(headers) - 1:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _table_to_prose_sentences(headers: list[list[str]], rows: list[list[str]], title: str) -> str:
    headers, rows = _trim_empty_columns(headers, rows)
    if not rows:
        return ""
    ncols = max([len(r) for r in headers + rows], default=0)
    col_names = [join_col_header(headers, c) or f"Column {c + 1}" for c in range(ncols)]
    sentences: list[str] = []
    last_label = ""
    for r in rows:
        label = r[0].strip() if r else ""
        kv_pairs = [
            f"{col_names[c]}: {r[c].strip()}"
            for c in range(1, ncols)
            if c < len(r) and r[c].strip()
        ]
        if label:
            last_label = label
        if kv_pairs:
            effective_label = label or last_label or col_names[0] or "Row"
            sentences.append(f"{effective_label} ({'; '.join(kv_pairs)}).")
        elif label:
            sentences.append(f"Section — {label}.")
    prefix = f"Summary of {title}: " if title else ""
    return prefix + " ".join(sentences)


def _render_tables_block(tables: list[dict[str, object]], mixed: bool = False, markdown: bool = True) -> list[str]:
    blocks: list[str] = []
    for idx, tbl in enumerate(tables):
        cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
        if cap:
            blocks.append(cap)
        use_md = (idx % 2 == 0) if mixed else markdown
        formatter = _format_markdown_table if use_md else _format_plain_text_table
        rendered = formatter(tbl.get("headers", []), tbl.get("rows", []))
        if rendered:
            blocks.append(rendered)
    return blocks


def render_document(record: dict[str, object], wrapper: str, narrative_addon: str = "") -> str:
    """Render an SEC or PMC record using one of the 4 prompt wrappers."""
    if wrapper not in WRAPPERS:
        raise ValueError(f"Unknown wrapper {wrapper!r}; expected one of {WRAPPERS}")

    source = record.get("source")
    if source == "sec_edgar":
        company = str(record.get("company_name") or "").strip()
        form = str(record.get("form") or "").strip()
        fdate = str(record.get("filing_date") or "").strip()
        report = str(record.get("report_name") or "").strip()
        unit_scale = str(record.get("unit_scale") or "").strip()
        scale_suffix = f" (Amounts {unit_scale})" if unit_scale and unit_scale != "unspecified" else ""
        header_line = f"{company} — Form {form} ({fdate}) — {report}{scale_suffix}"
        tables = [{"label": "", "caption": "", "headers": record.get("headers", []), "rows": record.get("rows", [])}]
        footnotes = [str(f) for f in record.get("footnotes", []) if str(f).strip()]
        prose = ""
    elif source == "pmc_oa":
        title = str(record.get("title") or "").strip()
        journal = str(record.get("journal_title") or "").strip()
        year = str(record.get("pub_year") or "").strip()
        header_line = f"{title} ({journal}, {year})" if journal else title
        tables = list(record.get("tables", []))
        footnotes = [str(fn).strip() for tbl in tables for fn in tbl.get("footnotes", []) if str(fn).strip()]
        prose = str(record.get("results_prose") or "").strip()
    else:
        raise ValueError(f"Unsupported record source {source!r}")

    parts = [header_line]
    if wrapper == "markdown_table":
        parts.extend(_render_tables_block(tables, markdown=True))
        if footnotes:
            parts.append("Footnotes:\n" + "\n".join(f"- {fn}" for fn in footnotes))
        if prose:
            parts.append("Results Excerpt:\n" + prose)
        if narrative_addon:
            parts.append("Narrative Note:\n" + narrative_addon)
    elif wrapper == "plain_text_table":
        parts.extend(_render_tables_block(tables, markdown=False))
        if footnotes:
            parts.append("\n".join(footnotes))
        if prose:
            parts.append(prose)
        if narrative_addon:
            parts.append(narrative_addon)
    elif wrapper == "pure_prose":
        for tbl in tables:
            cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
            sent = _table_to_prose_sentences(tbl.get("headers", []), tbl.get("rows", []), cap)
            if sent:
                parts.append(sent)
        if prose:
            parts.append(prose)
        if footnotes:
            parts.append("Notes: " + " ".join(footnotes))
        if narrative_addon:
            parts.append(narrative_addon)
    elif wrapper == "mixed_table_narrative":
        parts.extend(_render_tables_block(tables, mixed=True))
        if narrative_addon:
            parts.append("Management / Study Commentary:\n" + narrative_addon)
        if prose:
            parts.append("Narrative Results:\n" + prose)
        if footnotes:
            parts.append("Footnotes & Reconciliations:\n" + "\n".join(footnotes))

    return "\n\n".join(p for p in parts if p.strip())
