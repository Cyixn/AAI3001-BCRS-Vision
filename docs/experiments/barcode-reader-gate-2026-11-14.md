# Barcode reader: the 1000 px enlarge gate — 14 November 2026

Follow-up to [damaged-set-readers-2026-11-14](damaged-set-readers-2026-11-14.md). There,
the intact Pokka barcode in `phone/2.jpg` did not decode from the container
crop, but it did decode from a tight crop.

## Cause

`detector_app._barcode_detail` tries three readers in order:

1. ZXing on the full crop.
2. The OpenCV locator, with warp, enlarge and binarizer retries.
3. As a last resort, `_enlarged_barcodes`, which upscales the whole crop 2x
   and 3x.

Step 3 is skipped when the crop's long side is ≥ `DISTANT_CROP_MAX_SIDE = 1000`.
On large crops of a small barcode, nothing enlarges the bars. Pokka photo 2
decodes when 2x-enlarged tiles are tried.

## Variants

`scripts/evaluate_barcode_reader.py` swaps in each variant without editing the app:

- `baseline`: the app as is.
- `gate2000`: below 1000 px, unchanged. From 1000 px up to 2000 px, enlarge 2x
  (default binarizer, then FixedThreshold). At 2000 px and above, skip.
- `tiles`: from 1000 px up, 2x-enlarge overlapping 640 px tiles.

## Results

Catalog evidence photos (183, known values), right reads by long side:

| Long side | baseline | gate2000 | tiles |
|---|---:|---:|---:|
| native | 183 | 183 | 183 |
| 1600 | 176 | 181 | 180 |
| 1280 | 157 | **168** | **170** |
| 1000 | 128 | **153** | **155** |
| 800 | 119 | 119 | 119 |

- **Wrong values do not change:** 5 at 1280, 2 at 1000, 4 at 800, the same for
  every variant. These wrong reads already exist and have not been
  investigated yet.
- **Barcode-free frames** (207, at 1280 px): no variant decodes anything.
  Median time per call is 37 ms for baseline, 134 ms for gate2000 and 239 ms
  for tiles.
- **Damaged phone set:** only `tiles` reads Pokka `2.jpg`. gate2000 skips it
  because its long side is exactly 2000. No Coke Zero barcode decodes with
  any variant. Earlier, hand crops, ±30° rotations, 1–3x enlarging and every
  binarizer also failed, so those barcodes are obstructed.

**Live webcam clips** (`data/raw/single-item-2026-11-06/Video`, 1080p, intact
cans, every 3rd frame, container crops as the app makes them):

| Clip | Crops | baseline read | gate2000 read |
|---|---:|---:|---:|
| bandung | 156 | 0 | 0 |
| fnn | 120 | 0 | 0 |
| qoo | 211 | 0 | 0 |
| empty hands (2 clips) | — | 0 | 0 |

Median time per crop is about 200 ms for both. Sample frames show why. The
barcode faces the camera in only a few frames per clip, and there it is a
few dozen pixels wide and soft from focus and motion. No resampling recovers
bars that the sensor never resolved. This matches the
[ArTe-Lab locator result](barcode-locator-artelab-2026-11-13.md).

## Reading

- The 1000 px gate does cost reads, but only on **sharp stills**: photo
  uploads and close, well-focused frames. gate2000 recovers 11 to 25 of 183
  catalog photos at 1000–1280 px with no new wrong values. On a failed read it
  adds about 100 ms.
- **It does not fix live webcam scanning.** Live reads are limited by pixels and
  blur on the barcode, not by the reader. The live fix has to happen before the
  reader: ask the user to bring the barcode closer or turn the can, or request a
  higher camera resolution in `detector_web`.
- For damage eligibility, the barcode reader cannot yet tell an obstructed barcode
  from one that was too small to read. A "barcode hindered" verdict needs a
  frame where an intact barcode **would** decode.

## Applied (user's choice, same day)

In `detector_app._enlarged_barcodes`:

- Below 1000 px (`SMALL_CROP_MAX_SIDE`), it keeps scales (2, 3).
- From 1000 px up to 2000 px, it uses (2,).
- At 2000 px and above (`DISTANT_CROP_MAX_SIDE`), it skips the retry.

`tests/test_detector_app.py::test_enlarged_retry_is_only_for_small_distant_crops`
now covers all three ranges, and all 87 app tests pass. Re-running the
benchmark on the edited app gives 168/183 at 1280 px and 153/183 at 1000 px.
Wrong reads stay at 5 and 2, and the 207 barcode-free frames still give
0 decodes. These match the `gate2000` numbers above.
