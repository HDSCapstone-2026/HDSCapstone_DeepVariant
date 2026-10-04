#!/usr/bin/env python3
"""Render an HTML report directly from Cannon-produced TSV tables."""
from __future__ import annotations
import argparse, csv, html, json
from datetime import datetime, timezone
from pathlib import Path

TABLES = [
    ("Dataset inventory", "dataset_inventory.tsv"),
    ("Sample manifest", "sample_manifest.tsv"),
    ("Population summary", "population_summary.tsv"),
    ("Family summary", "family_summary.tsv"),
    ("File-size summary", "file_size_summary.tsv"),
    ("Callable-region summary", "callable_region_summary.tsv"),
    ("Benchmark overlap", "benchmark_region_overlap.tsv"),
    ("Benchmark accuracy", "benchmark_accuracy.tsv"),
    ("Sample variant metrics", "sample_variant_metrics.tsv"),
    ("Population variant metrics", "population_variant_metrics.tsv"),
    ("Allele-frequency spectrum", "allele_frequency_spectrum.tsv"),
]

INVENTORY_ASSETS = {"BED", "CRAI", "CRAM", "VCF", "VCF_INDEX"}
MANIFEST_COLUMNS = [
    "sample_id", "cohort", "source_dataset", "population", "superpopulation",
    "sex", "family_id", "father_id", "mother_id", "is_trio_child", "is_related",
]

def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))

def render_table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return '<p class="muted">No rows available.</p>'
    columns = list(rows[0])
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(c, 'NA')))}</td>" for c in columns) + "</tr>" for row in rows[:15])
    note = f'<p class="muted">Showing {min(15, len(rows))} of {len(rows)} rows.</p>'
    return f"{note}<div class=\"table-wrap\"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=Path("eda/tables"))
    parser.add_argument("--validation", type=Path, default=Path("eda/data/processed/validation_report.json"))
    parser.add_argument("--output", type=Path, default=Path("eda/reports/EDA_REPORT.html"))
    args = parser.parse_args()
    tables = {filename: read_tsv(args.tables / filename) for _, filename in TABLES}
    for filename in ("dataset_inventory.tsv", "file_size_summary.tsv"):
        tables[filename] = [
            row for row in tables[filename]
            if row.get("asset_type", "").upper() in INVENTORY_ASSETS
        ]
    tables["sample_manifest.tsv"] = [
        {column: row.get(column, "NA") for column in MANIFEST_COLUMNS}
        for row in tables["sample_manifest.tsv"]
    ]
    validation = json.loads(args.validation.read_text()) if args.validation.exists() else {}
    warnings = validation.get("warnings", [])
    sections = "".join(f"<section><h2>{html.escape(title)}</h2>{render_table(tables[filename])}</section>" for title, filename in TABLES)
    warning_list = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings) or "<li>None recorded.</li>"
    manifest_count = len(tables["sample_manifest.tsv"])
    variant_pops = sorted({row.get("superpopulation", "NA") for row in tables["population_variant_metrics.tsv"] if row.get("superpopulation") not in {"", "NA"}})
    variant_scope = ", ".join(variant_pops) if variant_pops else "not available"
    status = html.escape(str(validation.get("status", "UNAVAILABLE")))
    document = f"""<!doctype html><html><head><meta charset='utf-8'><title>Federated Variant Calling EDA</title><style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#17202a;margin:0}}main{{max-width:1200px;margin:auto;padding:36px 24px}}header,section{{background:white;border-radius:12px;padding:22px;margin-bottom:20px;box-shadow:0 2px 12px #0001}}h1{{color:#12355b}}h2{{color:#1d567e;border-bottom:2px solid #e7eef4;padding-bottom:8px}}.metric{{display:inline-block;background:#eef5f9;border-radius:10px;padding:14px 20px;margin:0 10px 16px 0;color:#12355b}}.metric b{{font-size:24px;display:block}}.pass{{color:#16734a}}.muted{{color:#687481;font-size:13px}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #e5e9ed;text-align:left;white-space:nowrap}}th{{background:#12355b;color:white}}tr:nth-child(even){{background:#f8fafb}}</style></head><body><main>
<header><h1>Federated Variant Calling EDA Report</h1><p>Generated {datetime.now(timezone.utc).isoformat()} from Cannon-produced tables.</p><p class='pass'><strong>Validation status: {status}</strong></p><div class='metric'><b>{manifest_count:,}</b>manifest samples</div><div class='metric'><b>{len(TABLES)}</b>required tables</div><div class='metric'><b>{len(warnings)}</b>validation warnings</div></header>
<section><h2>Executive interpretation</h2><p>This report presents observed resources and preserves unavailable analyses as <code>NA</code>. The inventory view is restricted to BED, CRAI, CRAM, VCF, and VCF-index assets. The sample view ends at family-relatedness fields; federated-site assignments are intentionally excluded from this presentation.</p><p>The current variant and allele-frequency sections cover <strong>{html.escape(variant_scope)}</strong> because the supplied joint VCF contains samples from that population only. The 3,202-sample manifest describes the intended cohort, but variant summaries cannot include samples absent from the VCF.</p></section>
<section><h2>Validation warnings</h2><ul>{warning_list}</ul></section>{sections}
</main></body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")
    print(f"wrote {args.output}")

if __name__ == "__main__":
    main()
