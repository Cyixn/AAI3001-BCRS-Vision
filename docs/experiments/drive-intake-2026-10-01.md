# New deposit-mark photo intake, 2026-10-01

The BCRS-symbol Drive folder contained 256 files at review time. Relative to the
previous 216-file audit, 40 photos are new: 28 timestamped photos from 28
September and 12 `IMG_46xx` photos uploaded on 1 October. The old 20
close-ups were already present before both intakes and are not new samples.

All 40 new photos were inspected locally. The 28 timestamped photos form 14
visually matched front/mark-side sequences, each showing a different product.
The 12 `IMG_46xx` photos form five clusters: Pocari Sweat, C.C. Lemon,
Nescafe Iced Caffe Latte, 100PLUS Pro, and Bodiez Protein Water. Bodiez also
appears in the timestamped sequence. C.C. Lemon, Nescafe, and 100PLUS Pro
extend older `IMG_4626`, `IMG_4630`, and `IMG_4633` close-up groups,
respectively. Those older groups had provisional product descriptions that
should be superseded by the visual identification here. The 40 additions thus
represent **18 product groups**, not 40 independent containers. Adjacent
views support same-item pairing, but exact physical identity across dates or
shelf views cannot be proven from photographs alone. Splits must use product
groups conservatively.

The group and Drive-ID mapping is in
`data/annotations/2026-10-01-drive-verified-groups.jsonl`. EXIF-oriented,
metadata-free local review copies are in `data/interim/bcrs-mark-review-oct1/`.
The mark review queue is
`data/annotations/deposit-mark-oct1-first-pass.jsonl`. The reviewer has now
confirmed all 40 photos: 22 positive photos with mark boxes and 18 photos
without an identifiable mark in the visible area. The three shelf photos
originally skipped during the assistant first pass were resolved during
review. These annotations are human-confirmed, but some positive boxes were
model-assisted proposals, so the review is not an independent blind test.
The original downloaded photos and annotation files are Git-ignored local
data; the images still live in Drive.

The local review page for this queue runs at <http://127.0.0.1:8770/>.
Every record began with `review_status=assistant_first_pass`; saving it in
the page changed that field to `reviewed` and recorded a UTC review time.
The page now explicitly announces completion once the last outstanding photo
is saved, instead of cycling back to the start.

The experimental C04 v2 mark model was run at 960 pixels for triage only.
It found marks in many new mark-side views, but missed the visible mark on
`20260928_182043.jpg` and the small front-edge mark on
`20260928_181843.jpg`. It also boxed non-mark graphics such as the Singapore
lion logo, halal symbol, recycling/handling icons, and Nutri-Grade badge.
Any accuracy estimate on these photos has that limitation because most draft
boxes were checked from this model's proposals.

Five beer-product groups are reserved from training in the group manifest:
Buzzer, Stella Artois, Chang Espresso Lager, Paulaner Weissbier, and 1664
Blanc. They provide ten held-out photos, five mark-positive and five
mark-negative. They were already seen during intake and the annotation
workflow, so they are held out from training but not untouched evaluation
material. A visual comparison with the previous C04 training dataset found
no matching products among those five groups. The remaining 13 product
groups enter training, including front views with lookalike logos.

The reviewed 40 photos were exported with the previous C04 dataset using
`src/bcrs_vision/data/mark_oct1.py`. The combined local dataset contains 86
training, 11 validation, and 27 test photos; the 10 newly reserved photos are
also copied into a separate holdout-only dataset for a same-set comparison
between the old and new checkpoints. The live scanner's Deposit Mark
criterion remains blocked pending evaluation on the reserved products and
wider live-camera-sized views. No new collection is required to run this
experiment.
