"""Draft product-list entries from team photos whose barcode decodes.

Writes one draft per barcode (JSONL) and an HTML sheet for the user's check.
Drafts carry no name or volume yet; those are read off the label later, and
only drafts the user accepts are merged into product_catalog.json.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from urllib.parse import quote

from bcrs_vision.grounding_labels import upright
from bcrs_vision.product_catalog import load_product_catalog
from seed_drive_annotation_queue import read_barcode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PHOTOS = DATA / "interim" / "drive-2026-10-26"
QUEUES = ("logo-closeups-queue.jsonl", "drive-2026-10-26-queue.jsonl")
REVIEWED = "container-drive-v1.jsonl"
MAX_EVIDENCE = 4


def reviewed_classes(queues: list[list[dict]], reviewed: list[dict]) -> dict[str, str]:
    """Container type per photo (path relative to data/) from the user's reviews."""
    classes: dict[str, str] = {}
    for rows in queues:
        for row in rows:
            if row.get("status") == "checked" and row.get("class_name"):
                classes[row["image_path"]] = row["class_name"]
    for row in reviewed:
        found = {o.get("class_name") for o in row.get("objects", [])} - {None}
        if row.get("review_status") == "reviewed" and len(found) == 1:
            classes.setdefault(row["image_path"], found.pop())
    return classes


def group_by_barcode(reads: list[dict]) -> dict[str, dict]:
    drafts: dict[str, dict] = {}
    for item in reads:
        code = item["barcode"]
        if not (code.isascii() and code.isdigit() and 8 <= len(code) <= 14):
            continue
        draft = drafts.setdefault(code, {"barcode": code, "evidence_images": [], "classes": set()})
        if len(draft["evidence_images"]) < MAX_EVIDENCE:
            draft["evidence_images"].append(item["image_path"])
        if item.get("reviewed_class"):
            draft["classes"].add(item["reviewed_class"])
    out = {}
    for code in sorted(drafts):
        draft = drafts[code]
        classes = sorted(draft.pop("classes"))
        out[code] = {**draft, "reviewed_classes": classes,
                     "container_class": classes[0] if len(classes) == 1 else None,
                     "status": "conflict" if len(classes) > 1 else "draft",
                     "name": None, "volume_ml": None}
    return out


def render_html(drafts: list[dict]) -> str:
    """Review sheet: photos per barcode, editable fields, and a button that saves the decisions."""
    rows = []
    for d in drafts:
        photos = "".join(
            f'<a href="{quote("../" + p.removeprefix("data/"))}" target="_blank">'
            f'<img loading="lazy" src="{quote("../" + p.removeprefix("data/"))}" alt=""></a>'
            for p in d["evidence_images"])
        options = "".join(f'<option value="{v}"{" selected" if d.get("decision") == v else ""}>{label}</option>'
                          for v, label in (("", "Not decided"), ("accept", "Accept"),
                                           ("fix", "Accept with my fixes"), ("reject", "Reject")))
        types = "".join(f'<option value="{v}"{" selected" if d.get("container_class") == v else ""}>{label}</option>'
                        for v, label in (("", "?"), ("plastic_bottle", "Plastic bottle"), ("metal_can", "Metal can")))
        note = html.escape(d.get("note") or "")
        flag = ' <b class="conflict">Your reviews disagree on the type</b>' if d["status"] == "conflict" else ""
        rows.append(
            f'<section data-barcode="{d["barcode"]}"><h2>{d["barcode"]}{flag}</h2><div class="photos">{photos}</div>'
            f'<div class="fields"><label>Name <input name="name" value="{html.escape(d.get("name") or "")}"></label>'
            f'<label>Volume (ml) <input name="volume_ml" type="number" value="{d.get("volume_ml") or ""}"></label>'
            f'<label>Type <select name="container_class">{types}</select></label>'
            f'<label>Decision <select name="decision">{options}</select></label></div>'
            f'{f"<p class=note>{note}</p>" if note else ""}</section>')
    data = json.dumps(drafts).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Product list check</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px;background:#fff;color:#001f1f}}
section{{border-top:1px solid #ddd;padding:12px 0}} h2{{font-size:18px;margin:0 0 8px}}
.photos{{display:flex;gap:8px;flex-wrap:wrap}} .photos img{{height:220px;border-radius:8px}}
.fields{{display:flex;gap:12px;flex-wrap:wrap;margin-top:8px}} input{{min-width:16em}}
.conflict{{color:#7a2251;font-size:14px}} .note{{color:#8a5810;margin:6px 0 0}}
header{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:2px solid #046645}}
button{{font:inherit;padding:8px 16px;border-radius:8px;border:0;background:#046645;color:#fff;cursor:pointer}}
</style></head><body><header><h1>Product list check ({len(drafts)} barcodes)</h1>
<p>Team photos, not the official BCRS registry. For each barcode, check the name, volume and type,
then pick a decision. Press Save to download <code>catalog-drafts.jsonl</code> and put it in
<code>data/annotations/</code>.</p><button id="save" type="button">Save decisions</button> <span id="left"></span></header>
{"".join(rows)}
<script>
const drafts={data};
function collect(){{return drafts.map(d=>{{const s=document.querySelector(`section[data-barcode="${{d.barcode}}"]`);
const v=n=>s.querySelector(`[name=${{n}}]`).value.trim();
return {{...d,name:v('name')||null,volume_ml:v('volume_ml')?Number(v('volume_ml')):null,
container_class:v('container_class')||null,decision:v('decision')||null}};}});}}
function count(){{document.getElementById('left').textContent=`${{collect().filter(d=>!d.decision).length}} not decided`;}}
document.addEventListener('change',count);count();
document.getElementById('save').addEventListener('click',()=>{{
const blob=new Blob([collect().map(d=>JSON.stringify(d)).join('\\n')+'\\n'],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='catalog-drafts.jsonl';a.click();}});
</script></body></html>
"""


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_outputs(drafts: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "catalog-drafts.jsonl").write_text("".join(json.dumps(d) + "\n" for d in drafts), encoding="utf-8")
    (out_dir / "catalog-drafts.html").write_text(render_html(drafts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA / "annotations")
    parser.add_argument("--render-only", action="store_true", help="rebuild the HTML sheet from the existing JSONL")
    args = parser.parse_args()
    if args.render_only:
        write_outputs(load_jsonl(args.out_dir / "catalog-drafts.jsonl"), args.out_dir)
        return
    annotations = DATA / "annotations"
    classes = reviewed_classes([load_jsonl(annotations / q) for q in QUEUES], load_jsonl(annotations / REVIEWED))
    known = load_product_catalog()
    photos = sorted(p for p in PHOTOS.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
    reads = []
    for path in photos:
        code = read_barcode(upright(path))
        if code:
            rel = path.relative_to(DATA).as_posix()
            reads.append({"barcode": code, "image_path": f"data/{rel}", "reviewed_class": classes.get(rel)})
    drafts = [d for code, d in group_by_barcode(reads).items() if code not in known]
    write_outputs(drafts, args.out_dir)
    conflicts = sum(d["status"] == "conflict" for d in drafts)
    print(f"photos read: {len(photos)}, photos with a barcode: {len(reads)}, "
          f"new barcodes: {len(drafts)}, conflicts: {conflicts}")


if __name__ == "__main__":
    main()
