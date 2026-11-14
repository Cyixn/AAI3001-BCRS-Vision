"""Filter the Open Food Facts Parquet dump to beverages in PET bottles or aluminium cans.

Source: https://huggingface.co/datasets/openfoodfacts/product-database (food.parquet), ODbL 1.0.
The dump is ~8 GB, so keep it outside OneDrive and pass its path with --dump.

A product matches when either
  - one structured `packagings` component pairs a bottle shape with a PET material
    (or a can shape with an aluminium material), or
  - its free `packaging_tags` name a PET bottle / aluminium can, or combine a bottle
    (can) tag with a PET (aluminium) tag.
Products matching both containers are written with container "both" (multi-packs, mislabels).
Spellings were chosen from a frequency count of beverage packaging values in the dump.
This is crowd-sourced data, not an official BCRS registry; nothing here is photo-checked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]

PET = ["en:pet-1-polyethylene-terephthalate", "en:pet-polyethylene-terephthalate", "en:pet-transparent",
       "en:pet-colored", "en:pet-opaque", "en:rpet-recycled-polyethylene-terephthalate",
       "en:rpet-transparent", "en:transparent-pet", "en:transparent-rpet", "en:bpet-biobased-pet"]
PET_BOTTLE_TAGS = ["en:pet-bottle", "it:bottiglia-pet", "en:bottiglia-pet", "de:pet-flasche",
                   "fr:bouteille-pet", "fr:bouteille-en-pet", "es:botella-pet"]
BOTTLE = ["en:bottle", "en:bottle-or-vial"]
ALUMINIUM = ["en:aluminium", "en:light-aluminium", "en:aluminum"]
CAN_TAGS = ["en:aluminium-can", "en:aluminum-can", "fr:canette-aluminium"]
CAN = ["en:can", "en:drink-can", "en:canette"]


def sql_list(values: list[str]) -> str:
    return "[" + ", ".join(f"'{v}'" for v in values) + "]"


def component_match(shapes: list[str], materials: list[str]) -> str:
    return (f"len(list_filter(coalesce(packagings, []), lambda p: list_contains({sql_list(shapes)}, p.shape)"
            f" and list_contains({sql_list(materials)}, p.material))) > 0")


def tag_match(exact: list[str], shapes: list[str], materials: list[str]) -> str:
    tags = "coalesce(packaging_tags, [])"
    return (f"(list_has_any({tags}, {sql_list(exact)}) or (list_has_any({tags}, {sql_list(shapes)})"
            f" and list_has_any({tags}, {sql_list(materials)})))")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, default=Path.home() / "datasets/openfoodfacts/food.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/external/openfoodfacts-beverages")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    pet_s, pet_t = component_match(BOTTLE, PET), tag_match(PET_BOTTLE_TAGS, BOTTLE, PET)
    can_s, can_t = component_match(CAN, ALUMINIUM), tag_match(CAN_TAGS, CAN, ALUMINIUM)
    con = duckdb.connect()
    con.sql(f"""
        create table bev as
        select code,
               coalesce(list_filter(product_name, lambda n: n.lang = 'main')[1].text, product_name[1].text) as product_name,
               brands, quantity, product_quantity, product_quantity_unit,
               categories_tags, countries_tags, packaging_tags,
               ({pet_s}) as pet_s, ({pet_t}) as pet_t, ({can_s}) as can_s, ({can_t}) as can_t,
               len(coalesce(packaging_tags, [])) = 0 and len(coalesce(packagings, [])) = 0 as no_packaging
        from read_parquet('{args.dump.as_posix()}')
        where list_contains(categories_tags, 'en:beverages') and not coalesce(obsolete, false)
    """)
    con.sql("""
        create table hits as
        select *, case when (pet_s or pet_t) and (can_s or can_t) then 'both'
                       when pet_s or pet_t then 'pet_bottle' else 'aluminium_can' end as container,
               case when pet_s or can_s then 'packagings' else 'packaging_tags' end as match_source,
               regexp_full_match(code, '[0-9]{13}') as is_ean13
        from bev where pet_s or pet_t or can_s or can_t
    """)
    csv = args.output / "off_beverages_pet_aluminium.csv"
    con.sql(f"""
        copy (select code, is_ean13, container, match_source, product_name, brands, quantity,
                     product_quantity, product_quantity_unit,
                     array_to_string(categories_tags, '|') as categories_tags,
                     array_to_string(countries_tags, '|') as countries_tags,
                     array_to_string(packaging_tags, '|') as packaging_tags
              from hits order by container, code)
        to '{csv.as_posix()}' (header, delimiter ',')
    """)

    count = lambda query: con.sql(query).fetchall()[0][0]  # noqa: E731
    summary = {
        "source": "https://huggingface.co/datasets/openfoodfacts/product-database (food.parquet)",
        "licence": "ODbL 1.0 (database), CC BY-SA (images); attribute Open Food Facts",
        "dump_bytes": args.dump.stat().st_size,
        "beverages": count("select count(*) from bev"),
        "beverages_without_any_packaging_info": count("select count(*) from bev where no_packaging"),
        "matched": count("select count(*) from hits"),
        "by_container": dict(con.sql("select container, count(*) from hits group by 1 order by 1").fetchall()),
        "by_match_source": dict(con.sql("select match_source, count(*) from hits group by 1 order by 1").fetchall()),
        "ean13_codes": count("select count(*) from hits where is_ean13"),
        "singapore": count("select count(*) from hits where list_contains(countries_tags, 'en:singapore')"),
        "rules": {"pet_materials": PET, "pet_bottle_tags": PET_BOTTLE_TAGS, "bottle_shapes": BOTTLE,
                  "aluminium_materials": ALUMINIUM, "aluminium_can_tags": CAN_TAGS, "can_shapes": CAN},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rules"}, indent=2))
    print(f"Wrote {csv}")


if __name__ == "__main__":
    main()
