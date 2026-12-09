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
    keep_cols = [
        c for c in range(max_cols)
        if any(c < len(r) and r[c].strip() for r in all_rows)
    ]
    if not keep_cols:
        return headers, rows
    trimmed_headers = [[r[c] if c < len(r) else "" for c in keep_cols] for r in headers]
    trimmed_rows = [[r[c] if c < len(r) else "" for c in keep_cols] for r in rows]
    return trimmed_headers, trimmed_rows


def _format_markdown_table(headers: list[list[str]], rows: list[list[str]]) -> str:
    headers, rows = _trim_empty_columns(headers, rows)
    if not headers and not rows:
        return ""
    ncols = max([len(r) for r in headers + rows], default=0)
    if ncols == 0:
        return ""

    if headers:
        col_labels = [join_col_header(headers, c) or f"Col {c + 1}" for c in range(ncols)]
    else:
        col_labels = [f"Col {c + 1}" for c in range(ncols)]

    lines = [
        "| " + " | ".join(col_labels) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in rows:
        padded = [(r[c].strip() if c < len(r) else "") for c in range(ncols)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _format_plain_text_table(headers: list[list[str]], rows: list[list[str]]) -> str:
    headers, rows = _trim_empty_columns(headers, rows)
    all_rows = headers + rows
    if not all_rows:
        return ""
    ncols = max(len(r) for r in all_rows)
    widths = [
        max((len(r[c].strip()) if c < len(r) else 0) for r in all_rows)
        for c in range(ncols)
    ]
    widths = [min(max(w, 3), 48) for w in widths]

    lines: list[str] = []
    for idx, r in enumerate(all_rows):
        formatted = []
        for c in range(ncols):
            val = r[c].strip() if c < len(r) else ""
            formatted.append(val.ljust(widths[c]) if c == 0 else val.rjust(widths[c]))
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
        kv_pairs = []
        for c in range(1, ncols):
            val = r[c].strip() if c < len(r) else ""
            if val:
                kv_pairs.append(f"{col_names[c]}: {val}")
        if label:
            last_label = label
        if kv_pairs:
            effective_label = label or last_label or col_names[0] or "Row"
            sentences.append(f"{effective_label} ({'; '.join(kv_pairs)}).")
        elif label:
            sentences.append(f"Section — {label}.")
    prefix = f"Summary of {title}: " if title else ""
    return prefix + " ".join(sentences)


def _build_sec_parts(record: dict[str, object]) -> tuple[str, list[dict[str, object]], list[str], str]:
    company = str(record.get("company_name") or "").strip()
    form = str(record.get("form") or "").strip()
    fdate = str(record.get("filing_date") or "").strip()
    report = str(record.get("report_name") or "").strip()
    unit_scale = str(record.get("unit_scale") or "unspecified").strip()
    header_line = f"{company} — Form {form} ({fdate}) — {report} (Amounts {unit_scale})"
    tables = [
        {
            "label": "",
            "caption": "",
            "headers": record.get("headers", []),
            "rows": record.get("rows", []),
            "footnotes": record.get("footnotes", []),
        }
    ]
    footnotes = [str(f) for f in record.get("footnotes", []) if str(f).strip()]
    return header_line, tables, footnotes, ""


def _build_pmc_parts(record: dict[str, object]) -> tuple[str, list[dict[str, object]], list[str], str]:
    title = str(record.get("title") or "").strip()
    journal = str(record.get("journal_title") or "").strip()
    year = str(record.get("pub_year") or "").strip()
    header_line = f"{title} ({journal}, {year})" if journal else title
    tables = list(record.get("tables", []))
    footnotes: list[str] = []
    for tbl in tables:
        for fn in tbl.get("footnotes", []):
            if str(fn).strip():
                footnotes.append(str(fn).strip())
    prose = str(record.get("results_prose") or "").strip()
    return header_line, tables, footnotes, prose


def render_document(
    record: dict[str, object],
    wrapper: str,
    narrative_addon: str = "",
    prose_override: str | None = None,
) -> str:
    """Render an SEC or PMC record using one of the 4 prompt wrappers."""
    if wrapper not in WRAPPERS:
        raise ValueError(f"Unknown wrapper {wrapper!r}; expected one of {WRAPPERS}")

    source = record.get("source")
    if source == "sec_edgar":
        header_line, tables, footnotes, prose = _build_sec_parts(record)
    elif source == "pmc_oa":
        header_line, tables, footnotes, prose = _build_pmc_parts(record)
    else:
        raise ValueError(f"Unsupported record source {source!r}")

    if prose_override is not None:
        prose = prose_override

    parts: list[str] = [header_line]

    if wrapper == "markdown_table":
        for tbl in tables:
            cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
            if cap:
                parts.append(cap)
            md = _format_markdown_table(tbl.get("headers", []), tbl.get("rows", []))
            if md:
                parts.append(md)
        if footnotes:
            parts.append("Footnotes:\n" + "\n".join(f"- {fn}" for fn in footnotes))
        if prose:
            parts.append("Results Excerpt:\n" + prose)
        if narrative_addon:
            parts.append("Narrative Note:\n" + narrative_addon)

    elif wrapper == "plain_text_table":
        for tbl in tables:
            cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
            if cap:
                parts.append(cap)
            pt = _format_plain_text_table(tbl.get("headers", []), tbl.get("rows", []))
            if pt:
                parts.append(pt)
        if footnotes:
            parts.append("\n".join(footnotes))
        if prose:
            parts.append(prose)
        if narrative_addon:
            parts.append(narrative_addon)

    elif wrapper == "pure_prose":
        prose_blocks: list[str] = []
        for tbl in tables:
            cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
            sent = _table_to_prose_sentences(tbl.get("headers", []), tbl.get("rows", []), cap)
            if sent:
                prose_blocks.append(sent)
        if prose:
            prose_blocks.append(prose)
        if footnotes:
            prose_blocks.append("Notes: " + " ".join(footnotes))
        if narrative_addon:
            prose_blocks.append(narrative_addon)
        parts.extend(prose_blocks)

    elif wrapper == "mixed_table_narrative":
        for idx, tbl in enumerate(tables):
            cap = f"{tbl.get('label', '')} {tbl.get('caption', '')}".strip()
            if cap:
                parts.append(cap)
            formatter = _format_markdown_table if idx % 2 == 0 else _format_plain_text_table
            rendered_tbl = formatter(tbl.get("headers", []), tbl.get("rows", []))
            if rendered_tbl:
                parts.append(rendered_tbl)
        if narrative_addon:
            parts.append("Management / Study Commentary:\n" + narrative_addon)
        if prose:
            parts.append("Narrative Results:\n" + prose)
        if footnotes:
            parts.append("Footnotes & Reconciliations:\n" + "\n".join(footnotes))

    return "\n\n".join(p for p in parts if p.strip())
