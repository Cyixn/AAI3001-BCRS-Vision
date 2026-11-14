# Synthetic dents vs. the scanner's mark and barcode readers — 14 November 2026

Follow-up to [condition-baseline-2026-11-14](condition-baseline-2026-11-14.md).
Eligibility rule from the user: a container is **not eligible** if damage hinders
**either** the BCRS mark **or** the barcode.

Question: if we paint artificial dents onto intact photos, do the readers the
scanner already has stop reading the mark or barcode? If they do, eligibility
could come from "can it still be read" without training a damage model.

## Method

- `scripts/synth_dents.py` defines the dent. It is a local pinch warp with a
  sharp fold line, with one flank darkened and the other lightened, a dark
  crease line plus a highlight, and 1–3 branching wrinkles. The footprint is an
  elongated Gaussian with radius 0.55 × the mark box. Contact sheets are in
  `runs/condition-synth-preview/`.
- `scripts/check_dent_readability.py` takes reviewed positive deposit-mark
  close-ups, one image per physical container (116 containers). Images in the
  frozen condition holdout are excluded.
- It runs the **live readers**: MarkPreview with mark-v4 at 1280, plus
  rotated/split fallbacks, and `detector_app._barcode_detail` (ZXing + OpenCV
  locator).
- Every image is checked at native phone resolution and at a webcam-like 1280 px
  long side.
- A mark counts as read when a detection has IoU > 0.3 with the reviewed box.
  The barcode counts as read when the same value as the original decodes.
- A source counts only when its original was fully readable (both mark and
  barcode). Dents are then placed over the mark, over the decoded barcode, and
  clear of both (≥ 1.5 radius from either box), with seed 3001.

## Results (1280 px, 63 fully readable sources)

| Variant | Mark still read | Barcode still read | Readers say eligible |
|---|---:|---:|---:|
| Original | 63/63 | 63/63 | 63/63 |
| Dent over mark | 53/63 (84%) | 60/63 | 50/63 (79%) |
| Dent over barcode | 63/63 | 33/63 (52%) | 33/63 (52%) |
| Dent clear of both | 63/63 | 62/63 | 62/63 (98%) |

At native resolution (66 sources) the pattern is the same: the mark survives
60/66 dents over it, and the barcode survives 33/66.

## Reading

- **Dents away from the mark and barcode are almost never rejected** (1/63).
  A reader-based rule does not falsely reject cosmetic damage.
- **A barcode dent breaks decoding about half the time.** ZXing either reads the
  correct number or reads nothing. No wrong numbers appeared.
- **The mark detector is tolerant.** It still finds the mark under 84% of these
  folds. Looking at examples (`runs/condition-dent-check/mark-examples.jpg`),
  the lost and still-read cases have dents of similar size. Mostly the dent
  crossed the logo's centre or arrows in the lost cases. Whether a creased but
  recognisable logo counts as "hindered" is a policy question. A detector that
  still finds it is arguably saying "not hindered".
- **The bigger problem is not damage.** Even undamaged, only 63/116 close-ups
  (54%) had a barcode decoded at 1280 px, because these photos are framed on
  the logo and the barcode is often cut off or angled. A scanner that
  requires both readers needs a turn-the-container flow before the
  damage question matters.

## Limits

- Synthetic dents are single folds of moderate size. They look like a creased
  label more than crushed metal, so this is a stress test, not a measurement
  on real damage.
- The sources are phone close-ups downscaled to 1280 px, not live webcam frames
  with motion blur.
- 63 sources from one review set, and one dent per variant per source.
- The real check is the user's curated damaged set (phone and webcam), labelled
  with mark/barcode obstruction, and later the frozen holdout.

Outputs: `runs/condition-dent-check/records.jsonl`, `summary.json`, and dented
examples (first 40 containers).
