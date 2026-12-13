"""PubMed Central Open Access (s3://pmc-oa-opendata/) JATS XML clinical trial extractor."""

import argparse
import json
import logging
import re
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from lxml import etree

from scripts.competition.numeric_parsing import extract_nontrivial_numbers
from scripts.competition.table_grid import expand_table_grid, parse_span_attr, render_pipe_lines

logger = logging.getLogger(__name__)

PMC_BUCKET = "pmc-oa-opendata"
_TRAIN_PREFIXES = ("metadata/PMC95", "metadata/PMC102", "metadata/PMC108", "metadata/PMC113", "metadata/PMC117")
_TEST_PREFIXES = tuple(f"metadata/PMC{i}" for i in range(120, 133))

_CLINICAL_TITLE_RE = re.compile(
    r"\b(?:randomized|randomised|clinical\s+trial|placebo|double[\s-]blind|open[\s-]label|"
    r"phase\s+(?:i|ii|iii|iv|1|2|3|4)|rct|patients|efficacy|safety\s+and\s+efficacy|"
    r"controlled\s+trial|intervention|cohort)\b",
    re.IGNORECASE,
)
_RCT_BODY_RE = re.compile(
    r"\b(?:randomized|randomised|randomly\s+assigned|intention[\s-]to[\s-]treat|"
    r"per[\s-]protocol|placebo|control\s+group|intervention\s+group|clinical\s+trial|"
    r"trial\s+registration|nct\d{8}|primary\s+outcome|confidence\s+interval)\b",
    re.IGNORECASE,
)
_ITT_PP_TRAP_RE = re.compile(
    r"\b(?:intention[\s-]to[\s-]treat|itt\b|per[\s-]protocol|pp\s+population|"
    r"continuity\s+correction|yates|fisher|welch)\b",
    re.IGNORECASE,
)
_STAT_PROSE_RE = re.compile(
    r"(?:\bp\s*[<=>]\s*0?\.\d+|\b95%\s*ci\b|\b(?:t|f|z|r|chi2|χ2)\s*\([^)]+\)\s*=)",
    re.IGNORECASE,
)


def resolve_pmc_split(journal_key: str, pub_year: int) -> str | None:
    """Assign deterministic zero-leakage split by (journal key from resolve_journal_key, pub_year)."""
    bucket = zlib.crc32(journal_key.encode("utf-8")) % 5
    if bucket == 0 and pub_year >= 2025:
        return "test"
    if bucket != 0 and 2020 <= pub_year <= 2024:
        return "train_val"
    return None


def build_anonymous_s3_client(max_pool_connections: int = 32):
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED, max_pool_connections=max_pool_connections),
    )


def extract_s3_key_from_url(s3_url: str) -> str | None:
    """Strip bucket prefix and query string from an s3://pmc-oa-opendata/ URL."""
    prefix = f"s3://{PMC_BUCKET}/"
    if not s3_url.startswith(prefix):
        return None
    return s3_url[len(prefix) :].split("?", 1)[0]


_BLOCK_TAGS = frozenset({"p", "label", "title", "break", "li", "div", "fn"})
_NEG_EXP_SUP_RE = re.compile(r"^[-−]\d+$")


def _append_sup_if_math(parts: list[str], node: etree._Element) -> None:
    sup_txt = "".join(node.itertext()).strip()
    tail_prefix = "".join(parts).rstrip()
    if sup_txt == "2" and tail_prefix.endswith(("χ", "X", "x", "chi", "Chi")):
        parts.append("2")
    elif _NEG_EXP_SUP_RE.match(sup_txt):
        parts.append(f"^{sup_txt}")


def _extract_clean_element_text(elem: etree._Element) -> str:
    """Extract element text while stripping inline xref/sup footnote markers (preserving math exponents)."""
    parts: list[str] = []

    def _walk(node: etree._Element) -> None:
        tag = etree.QName(node).localname if isinstance(node.tag, str) else ""
        if tag == "sup":
            _append_sup_if_math(parts, node)
            if node.tail:
                parts.append(node.tail)
            return
        if tag == "xref":
            if node.tail:
                parts.append(node.tail)
            return
        if tag in _BLOCK_TAGS and parts and not parts[-1].endswith((" ", "\n")):
            parts.append(" ")
        if node.text:
            parts.append(node.text)
        for child in node:
            _walk(child)
        if tag in _BLOCK_TAGS and parts and not parts[-1].endswith((" ", "\n")):
            parts.append(" ")
        if node.tail:
            parts.append(node.tail)

    _walk(elem)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _extract_raw_jats_tr(tr: etree._Element) -> list[tuple[str, int, int]]:
    return [
        (_extract_clean_element_text(cell), parse_span_attr(cell.get("colspan")), parse_span_attr(cell.get("rowspan")))
        for cell in tr
        if isinstance(cell.tag, str) and etree.QName(cell).localname in ("th", "td")
    ]


def _parse_jats_tables(root: etree._Element) -> list[dict[str, object]]:
    tables: list[dict[str, object]] = []
    for tw in root.findall(".//table-wrap"):
        label = re.sub(r"\s+", " ", "".join(tw.find("label").itertext())).strip() if tw.find("label") is not None else ""
        cap_el = tw.find("caption")
        caption = re.sub(r"\s+", " ", "".join(cap_el.itertext())).strip() if cap_el is not None else ""

        tbl = tw.find(".//table")
        if tbl is None:
            continue

        raw_headers: list[list[tuple[str, int, int]]] = []
        thead = tbl.find("thead")
        if thead is not None:
            for tr in thead.findall("tr"):
                cells = _extract_raw_jats_tr(tr)
                if any(text for text, _, _ in cells):
                    raw_headers.append(cells)

        headers = expand_table_grid(raw_headers, repeat_rowspan=True, repeat_colspan=True)
        rows: list[list[str]] = []
        tbodies = tbl.findall("tbody")
        if not tbodies:
            tbodies = [tbl]
        for tbody in tbodies:
            raw_body_rows: list[list[tuple[str, int, int]]] = []
            for tr in tbody.findall("tr"):
                if thead is not None and tr.getparent() is thead:
                    continue
                cells = _extract_raw_jats_tr(tr)
                if any(text for text, _, _ in cells):
                    raw_body_rows.append(cells)
            rows.extend(expand_table_grid(raw_body_rows, repeat_rowspan=False))

        if not rows:
            continue

        max_cols = max([len(r) for r in headers + rows], default=0)
        if max_cols < 2:
            continue
        headers = [r + [""] * (max_cols - len(r)) for r in headers]
        rows = [r + [""] * (max_cols - len(r)) for r in rows]

        foot_el = tw.find("table-wrap-foot")
        footnotes = []
        if foot_el is not None:
            fn_txt = re.sub(r"\s+", " ", " ".join(foot_el.itertext())).strip()
            if fn_txt:
                footnotes.append(fn_txt)

        tables.append(
            {
                "label": label,
                "caption": caption,
                "headers": headers,
                "rows": rows,
                "footnotes": footnotes,
            }
        )
    return tables


def _extract_clean_prose_text(elem: etree._Element) -> str:
    """Extract paragraph prose while skipping embedded tables, figures, citation xrefs, and duplicate math."""
    parts: list[str] = []

    def _walk(node: etree._Element) -> None:
        tag = etree.QName(node).localname if isinstance(node.tag, str) else ""
        if tag in ("table-wrap", "fig", "tex-math", "annotation", "annotation-xml"):
            if node.tail:
                parts.append(node.tail)
            return
        if tag == "sup":
            _append_sup_if_math(parts, node)
            if node.tail:
                parts.append(node.tail)
            return
        if tag == "xref" and (node.get("ref-type") or "").lower() not in ("table", "fig"):
            if node.tail:
                parts.append(node.tail)
            return
        if tag == "alternatives":
            # Render only the primary child (prefer math over tex-math) to avoid duplicated formulas.
            chosen = None
            for child in node:
                if isinstance(child.tag, str) and etree.QName(child).localname != "tex-math":
                    chosen = child
                    break
            if chosen is not None:
                _walk(chosen)
            if node.tail:
                parts.append(node.tail)
            return
        if tag in _BLOCK_TAGS and parts and not parts[-1].endswith((" ", "\n")):
            parts.append(" ")
        if node.text:
            parts.append(node.text)
        for child in node:
            _walk(child)
        if tag in _BLOCK_TAGS and parts and not parts[-1].endswith((" ", "\n")):
            parts.append(" ")
        if node.tail:
            parts.append(node.tail)

    _walk(elem)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _extract_results_prose(root: etree._Element) -> str:
    chunks: list[str] = []
    for sec in root.findall(".//body/sec"):
        sec_type = (sec.get("sec-type") or "").lower()
        title_el = sec.find("title")
        sec_title = "".join(title_el.itertext()).strip().lower() if title_el is not None else ""
        if "result" in sec_type or "result" in sec_title or "finding" in sec_title or "efficacy" in sec_title:
            for p in sec.findall(".//p"):
                if any(
                    etree.QName(anc).localname in ("table-wrap", "fig")
                    for anc in p.iterancestors()
                    if isinstance(anc.tag, str)
                ):
                    continue
                txt = _extract_clean_prose_text(p)
                if txt:
                    chunks.append(txt)
    return "\n\n".join(chunks)


def _extract_pub_year(root: etree._Element, citation: str) -> int | None:
    for pub_type in ("epub", "ppub", "collection", "pmc-release"):
        year_txt = root.findtext(f".//article-meta/pub-date[@pub-type='{pub_type}']/year")
        if year_txt and year_txt.strip().isdigit():
            return int(year_txt.strip())
    for year_el in root.findall(".//article-meta/pub-date/year"):
        if year_el.text and year_el.text.strip().isdigit():
            return int(year_el.text.strip())
    match = re.search(r"\b(19\d{2}|20\d{2})\b", citation)
    return int(match.group(1)) if match else None


def resolve_journal_key(root: etree._Element, journal_title: str) -> tuple[str, list[str]]:
    """Return (era-stable journal split key, sorted ISSNs): the NLM title abbreviation, else the lowest ISSN, else the
    title. JATS tags ISSNs with ``pub-type`` or ``publication-format`` by era, so a single tagged ISSN is not stable."""
    issns = sorted({(el.text or "").strip().upper() for el in root.findall(".//journal-meta/issn") if (el.text or "").strip()})
    nlm_ta = (root.findtext(".//journal-meta/journal-id[@journal-id-type='nlm-ta']") or "").strip()
    if nlm_ta:
        return f"nlm:{nlm_ta.lower()}", issns
    if issns:
        return f"issn:{issns[0]}", issns
    return f"title:{journal_title.lower()}", issns


def _render_plain_pmc(title: str, tables: list[dict[str, object]], prose: str) -> str:
    parts = [title]
    for tbl in tables:
        if tbl["label"] or tbl["caption"]:
            parts.append(f"{tbl['label']} {tbl['caption']}".strip())
        parts.extend(render_pipe_lines(tbl["headers"], tbl["rows"]))
        parts.extend(tbl["footnotes"])
    if prose:
        parts.append(prose)
    return "\n".join(parts)


def _truncate_prose_by_paragraphs(prose: str, max_chars: int = 8000) -> str:
    """Truncate prose cleanly at paragraph boundaries without slicing inside numbers."""
    if len(prose) <= max_chars:
        return prose
    kept: list[str] = []
    total = 0
    for para in prose.split("\n\n"):
        if total + len(para) + 2 > max_chars:
            break
        kept.append(para)
        total += len(para) + 2
    return "\n\n".join(kept)


def _fetch_and_parse_article(s3_client, meta_key: str, target_split: str) -> dict[str, object] | None:
    try:
        meta_obj = s3_client.get_object(Bucket=PMC_BUCKET, Key=meta_key)
        meta = json.loads(meta_obj["Body"].read().decode("utf-8"))
    except (ClientError, BotoCoreError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.debug("Skipping PMC metadata %s: %s", meta_key, exc)
        return None

    if not meta.get("is_pmc_openaccess") or meta.get("is_retracted") or meta.get("is_historical_ocr"):
        return None
    title = str(meta.get("title") or "").strip()
    citation = str(meta.get("citation") or "").strip()
    if not _CLINICAL_TITLE_RE.search(title):
        return None

    # Fast pre-check on citation year when present before pulling full XML.
    cit_year_match = re.search(r"\b(19\d{2}|20\d{2})\b", citation)
    if cit_year_match:
        cit_year = int(cit_year_match.group(1))
        if target_split == "test" and cit_year < 2025:
            return None
        if target_split == "train_val" and not (2020 <= cit_year <= 2024):
            return None

    xml_key = extract_s3_key_from_url(str(meta.get("xml_url") or ""))
    if not xml_key:
        return None

    try:
        xml_bytes = s3_client.get_object(Bucket=PMC_BUCKET, Key=xml_key)["Body"].read()
        root = etree.fromstring(xml_bytes)
    except (ClientError, BotoCoreError, etree.XMLSyntaxError) as exc:
        logger.debug("Skipping PMC XML %s: %s", xml_key, exc)
        return None

    pub_year = _extract_pub_year(root, citation)
    if pub_year is None:
        return None

    journal_title = (root.findtext(".//journal-meta/journal-title-group/journal-title") or "").strip()
    journal_key, journal_issns = resolve_journal_key(root, journal_title)
    split = resolve_pmc_split(journal_key, pub_year)
    if split != target_split:
        return None

    full_body_text = " ".join(root.xpath("string(//body)").split())
    if not _RCT_BODY_RE.search(full_body_text):
        return None

    tables = _parse_jats_tables(root)
    results_prose = _extract_results_prose(root)
    if not tables and not _STAT_PROSE_RE.search(results_prose):
        return None

    plain_text = _render_plain_pmc(title, tables, results_prose)
    nontrivial = extract_nontrivial_numbers(plain_text)
    if len(nontrivial) < 4:
        return None

    est_tokens = max(1, len(plain_text) // 4)
    if est_tokens > 8000:
        trimmed_prose = _truncate_prose_by_paragraphs(results_prose, max_chars=8000)
        plain_text = _render_plain_pmc(title, tables[:3], trimmed_prose)
        nontrivial = extract_nontrivial_numbers(plain_text)
        est_tokens = max(1, len(plain_text) // 4)
        if len(nontrivial) < 4 or est_tokens > 8000:
            return None
        tables = tables[:3]
        results_prose = trimmed_prose

    pmid_raw = meta.get("pmid") or root.findtext(".//article-id[@pub-id-type='pmid']")
    pmcid = str(meta.get("pmcid") or "").strip()
    if not pmcid:
        return None

    return {
        "doc_id": f"pmc_{pmcid}",
        "source": "pmc_oa",
        "split": split,
        "pmcid": pmcid,
        "pmid": str(pmid_raw) if pmid_raw is not None else "",
        "doi": str(meta.get("doi") or ""),
        "journal_issn": journal_issns[0] if journal_issns else "",
        "journal_issns": journal_issns,
        "journal_key": journal_key,
        "journal_title": journal_title,
        "pub_year": pub_year,
        "title": title,
        "tables": tables,
        "results_prose": results_prose,
        "has_itt_pp_trap": bool(_ITT_PP_TRAP_RE.search(plain_text)),
        "nontrivial_number_count": len(nontrivial),
        "est_tokens": est_tokens,
        "length_bucket": "long" if est_tokens > 3200 else "standard",
        "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
    }


def _collect_split_articles(
    s3_client,
    prefixes: tuple[str, ...],
    target_split: str,
    target_count: int,
    max_keys_scanned: int,
    workers: int,
) -> list[dict[str, object]]:
    """Scan PMC metadata JSON prefixes in S3 and collect matching articles."""
    collected: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    scanned = 0

    per_prefix_cap = max(1, max_keys_scanned // max(1, len(prefixes)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for prefix in prefixes:
            if len(collected) >= target_count or scanned >= max_keys_scanned:
                break
            prefix_scanned = 0
            paginator = s3_client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=PMC_BUCKET, Prefix=prefix, PaginationConfig={"PageSize": 250}):
                if len(collected) >= target_count or scanned >= max_keys_scanned or prefix_scanned >= per_prefix_cap:
                    break
                keys = [obj["Key"] for obj in page.get("Contents", []) if obj["Key"].endswith(".json")]
                if not keys:
                    continue
                remaining_scan = min(max_keys_scanned - scanned, per_prefix_cap - prefix_scanned)
                keys = keys[:remaining_scan]
                scanned += len(keys)
                prefix_scanned += len(keys)

                futures = [pool.submit(_fetch_and_parse_article, s3_client, k, target_split) for k in keys]
                for fut in as_completed(futures):
                    rec = fut.result()
                    if rec is None:
                        continue
                    uid = rec["pmid"] or rec["pmcid"]
                    if uid in seen_ids:
                        continue
                    seen_ids.add(uid)
                    collected.append(rec)
                    if len(collected) >= target_count:
                        break

    return collected[:target_count]


def extract_pmc_articles(
    out_dir: Path,
    split_filter: str = "both",
    max_articles: int = 100,
    max_keys_scanned: int = 3000,
    workers: int = 12,
) -> dict[str, int]:
    """Ingest PMC OA clinical trial XMLs anonymously from S3 and write split JSONLs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s3_client = build_anonymous_s3_client(max_pool_connections=max(16, workers * 2))
    counts = {"train_val": 0, "test": 0}

    targets: list[tuple[str, tuple[str, ...], int]] = []
    if split_filter in ("both", "train_val"):
        n_train = max(1, (max_articles * 4) // 5) if split_filter == "both" else max_articles
        targets.append(("train_val", _TRAIN_PREFIXES, n_train))
    if split_filter in ("both", "test"):
        n_test = max(1, max_articles - ((max_articles * 4) // 5)) if split_filter == "both" else max_articles
        targets.append(("test", _TEST_PREFIXES, n_test))

    for split_name, prefixes, target_n in targets:
        articles = _collect_split_articles(
            s3_client=s3_client,
            prefixes=prefixes,
            target_split=split_name,
            target_count=target_n,
            max_keys_scanned=max_keys_scanned,
            workers=workers,
        )
        out_path = out_dir / f"pmc_{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in articles:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[split_name] = len(articles)

    return counts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PMC OA extraction."""
    parser = argparse.ArgumentParser(description="Extract PMC OA clinical trial XMLs anonymously from S3.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for pmc_*.jsonl.")
    parser.add_argument("--split", choices=["both", "train_val", "test"], default="both")
    parser.add_argument("--max-articles", type=int, default=40)
    parser.add_argument("--max-keys-scanned", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    """Run PMC OA clinical trial extraction."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    counts = extract_pmc_articles(
        out_dir=args.out_dir,
        split_filter=args.split,
        max_articles=args.max_articles,
        max_keys_scanned=args.max_keys_scanned,
        workers=args.workers,
    )
    logger.info("PMC extraction finished: %s", counts)


if __name__ == "__main__":
    main()
