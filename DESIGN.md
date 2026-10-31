---
name: BCRS Vision
description: A returner's calm checklist for pre-screening beverage containers before the reverse vending machine.
colors:
  ground: "#ffffff"
  sand: "#f7f6f2"
  sand-deep: "#efede6"
  ink: "#001f1f"
  ink-2: "#455252"
  ink-3: "#5f6e6e"
  line: "rgba(0, 31, 31, .1)"
  line-strong: "rgba(0, 31, 31, .18)"
  hover: "rgba(0, 31, 31, .04)"
  green: "#046645"
  green-hover: "#035537"
  mint: "#cdface"
  mint-ink: "#2a4e1c"
  teal: "#b1f0e7"
  teal-ink: "#003d3d"
  butter: "#fff3c2"
  butter-ink: "#8a5810"
  rose: "#fde5ff"
  rose-ink: "#7a2251"
  lime: "#eff5ce"
  lime-ink: "#515c0b"
  feed-dark: "#0f1f1f"
  secondary-hover: "#bdf3bf"
  live: "#1a9c5b"
  dot: "#9aa6a6"
  meter-low: "#1a9c5b"
  meter-some: "#d39b16"
  meter-heavy: "#c0397a"
  dark-ground: "#0c1c1b"
  dark-sand: "#142725"
  dark-sand-deep: "#1c3331"
  dark-ink: "#e9f3ef"
  dark-ink-2: "#b4c6c1"
  dark-ink-3: "#8fa39d"
  dark-green: "#b4f0b7"
  dark-green-hover: "#c9f6cb"
  dark-mint: "#173d2a"
  dark-mint-ink: "#bdf3c0"
  dark-secondary-hover: "#1e4b34"
  dark-teal: "#123b37"
  dark-teal-ink: "#a6ece1"
  dark-butter: "#3a3117"
  dark-butter-ink: "#f5d88a"
  dark-rose: "#3c1d36"
  dark-rose-ink: "#f5c4ee"
  dark-lime: "#272f14"
  dark-lime-ink: "#d9e69c"
  dark-focus: "#8fe3a0"
  dark-live: "#6fdc8f"
  dark-dot: "#6f837e"
  dark-feed: "#061110"
  dark-meter-low: "#6fdc8f"
  dark-meter-some: "#f2c75c"
  dark-meter-heavy: "#f08acb"
  track-1: "#12b5a5"
  track-2: "#7fb800"
  track-3: "#f08a24"
  track-4: "#9b6bf2"
  track-5: "#e8559a"
  track-6: "#3d8bf2"
  track-7: "#e5b700"
  track-8: "#2fae6a"
typography:
  display:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "clamp(36px, 4.7vw, 67px)"
    fontWeight: 500
    lineHeight: 0.95
    letterSpacing: "-0.024em"
  display-compact:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "clamp(28px, 7.6vw, 40px)"
    fontWeight: 500
    lineHeight: 0.95
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "22px"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "17px"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "tnum"
  lead:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.4
  detail:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  control:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "15px"
    fontWeight: 500
    lineHeight: 1.2
  brand:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "19px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  empty-title:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "20px"
    fontWeight: 500
    lineHeight: 1.3
  figure:
    fontFamily: "Figtree, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "24px"
    fontWeight: 500
    lineHeight: 1.1
    letterSpacing: "-0.02em"
    fontFeature: "tnum"
rounded:
  xs: "3px"
  focus: "6px"
  sm: "8px"
  thumb-sm: "9px"
  thumb: "10px"
  btn: "12px"
  tile: "14px"
  row: "16px"
  card: "20px"
  panel-compact: "28px"
  panel: "40px"
  pill: "999px"
spacing:
  xs: "8px"
  sm: "14px"
  md: "24px"
  lg: "32px"
  xl: "40px"
  xxl: "48px"
components:
  button-primary:
    backgroundColor: "{colors.green}"
    textColor: "{colors.mint}"
    rounded: "{rounded.btn}"
    padding: "10px 18px"
    height: "44px"
  button-primary-hover:
    backgroundColor: "{colors.green-hover}"
  button-secondary:
    backgroundColor: "{colors.mint}"
    textColor: "{colors.green}"
    rounded: "{rounded.btn}"
    padding: "10px 18px"
    height: "44px"
  button-quiet:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.btn}"
    padding: "10px 18px"
    height: "44px"
  button-quiet-hover:
    backgroundColor: "{colors.hover}"
  select:
    backgroundColor: "{colors.ground}"
    textColor: "{colors.ink}"
    rounded: "{rounded.btn}"
    padding: "10px 38px 10px 14px"
    height: "44px"
  panel-sand:
    backgroundColor: "{colors.sand}"
    rounded: "{rounded.panel}"
    padding: "24px"
  track-card:
    backgroundColor: "{colors.ground}"
    rounded: "{rounded.card}"
  status-pill:
    backgroundColor: "{colors.sand}"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.pill}"
    padding: "6px 12px 6px 10px"
  status-pill-live:
    backgroundColor: "{colors.mint}"
    textColor: "{colors.mint-ink}"
  count-pill:
    backgroundColor: "{colors.teal}"
    textColor: "{colors.teal-ink}"
    rounded: "{rounded.pill}"
    height: "26px"
  check-pass:
    backgroundColor: "{colors.mint}"
    textColor: "{colors.mint-ink}"
    rounded: "{rounded.pill}"
  check-working:
    backgroundColor: "{colors.butter}"
    textColor: "{colors.butter-ink}"
    rounded: "{rounded.pill}"
  check-problem:
    backgroundColor: "{colors.rose}"
    textColor: "{colors.rose-ink}"
    rounded: "{rounded.pill}"
  check-waiting:
    backgroundColor: "{colors.sand}"
    textColor: "{colors.ink-3}"
    rounded: "{rounded.pill}"
---

# Design System: BCRS Vision

## Overview

**Creative North Star: "The Returner's Calm Checklist"**

BCRS Vision follows lattice.com closely, by the user's explicit pin: a white ground, warm sand panels with very soft 40px corners, deep teal ink, a forest-green action colour with mint text, and Lattice's pastel tile pairs. The scanner reads as an HR-calm checklist that a hawker or office cleaner can trust at a glance, not as a machine-vision control room. Density is moderate: one feed panel beside one register of item cards, generous outer padding, and small tinted tiles that carry state.

The world is flat and tonal. Depth comes from sand against white and from tinted pastel tiles, never from shadow. Every state the scanner reports is a background/ink pair taken from the same pastel family, so a check reads by colour field and word together, never by colour alone. The one place colour gets loud is the live feed, where each tracked item gets a saturated track colour that follows it from the outline on the video to the dot on its card.

The world refuses the category's default: a dark telemetry console with mono labels and a neon accent. Technical telemetry exists but sits in collapsed disclosures on sand.

**Key Characteristics:**
- Two themes from one token set. Light: white ground, sand panels, deep teal ink. Dark: the same pairs on a deep teal-green ground. The theme follows the system setting until someone uses the moon-bottle switch, which is then remembered.
- Forest-green primary action with mint text; mint secondary with green text.
- State carried by pastel pairs: mint pass, butter working, rose problem, sand waiting.
- One grotesque (Figtree, standing in for Lattice's Matter) at medium weight with tight negative tracking.
- Rounded everything: 12px buttons, 20px cards, 40px panels, pill tags.
- Drawn line icons from an inline SVG sprite, 1.8 stroke, round caps.
- Built to a strict CSP: self-hosted font, no data: images, no external styles or fonts.

## Colors

A light, warm-neutral world with one deep green voice and a family of pastel tile pairs, each pastel always worn with its own dark ink.

### Primary
- **Forest Action Green** (green): the primary button fill, toggle accent, feed-note bullets and the focus ring. Hover deepens to **Forest Shade** (green-hover).
- **Mint Leaf** (mint): text on Forest Action Green, the secondary button fill, the live status pill, text selection, and the pass state.

### Secondary (state pairs)
- **Mint Leaf / Moss Ink** (mint / mint-ink): pass. Also "live" on status pills.
- **Butter / Amber Ink** (butter / butter-ink): working; the check icon spins.
- **Rose / Plum Ink** (rose / rose-ink): problem, covering both warn and fail. A problem card tints its whole head rose.
- **Sand / Ink 3** (sand / ink-3): waiting.

### Tertiary
- **Lagoon Teal / Deep Teal Ink** (teal / teal-ink): the item count pill and the empty camera feed.
- **Lime Wash / Olive Ink** (lime / lime-ink): the empty register and the experimental shape-check strip.
- **Track colours** (track-1 … track-8): saturated hues assigned to items by ID, in order, drawn as outlines over the feed and as a 10px dot with a 3px 25% halo on the item card. Past eight items the build falls back to `hsl(id × 137.508 75% 72%)`. They exist to be seen over video (feed-dark), not to fill surfaces.

### Neutral
- **Paper White** (ground): page, top bar, cards, select fields.
- **Warm Sand** (sand): the feed panel, telemetry tiles, card feet, thumbnails, the waiting state. Lattice's measured panel value.
- **Deep Sand** (sand-deep): reserved darker sand step.
- **Deep Teal Ink** (ink): all primary text. Never pure black.
- **Ink 2 / Ink 3** (ink-2, ink-3): supporting copy and quiet metadata.
- **Hairlines** (line, line-strong): 1px borders and dividers as translucent ink; hover tint (hover) is the same ink at 4%.
- **Feed Dark** (feed-dark): only behind live video.

### Damage meter colours
- **Meter Green / Meter Amber / Meter Pink** (meter-low, meter-some, meter-heavy): saturated fills for the damage bar and the batch summary bar only. Damage under 15% is low, 15–39% some, 40% and over heavy (`DAMAGE_SOME`, `DAMAGE_HEAVY` in container-tracks.js).

### Dark theme
Every token has a dark value (the `dark-*` entries above), applied under `prefers-color-scheme: dark` unless `data-theme="light"` is set, and always under `data-theme="dark"`. The ground is a deep teal-green (#0c1c1b), never near-black, and there is no neon accent. Mint swaps roles: the primary button becomes light mint (dark-green) with dark green text (dark-mint), and every state pair becomes a dark tinted fill with light ink. All text pairs measure 5.5:1 or better. The theme fades over 0.35s when switched, unless the visitor prefers reduced motion.

### Named Rules
**The Paired Pastel Rule.** A pastel never appears without its own ink: mint with mint-ink, butter with butter-ink, rose with rose-ink, teal with teal-ink, lime with lime-ink. The exception is Forest Action Green, which wears mint as its text.

**The Four States Rule.** Check state has exactly four colour fields: mint pass, butter working, rose problem (warn and fail together), sand waiting. Every state also carries an icon and a word.

**The One Colour Per Item Rule.** A track colour belongs to one item for the whole session; it is used for the feed outline and the card dot, and nowhere else.

## Typography

**Display Font:** Figtree (with Segoe UI, system-ui, -apple-system, sans-serif)
**Body Font:** Figtree
**Label/Mono Font:** none; labels stay in Figtree.

**Character:** A single friendly grotesque, self-hosted (`/figtree.woff2`, weights 400–600) as the stand-in for Lattice's commercial Matter, because the server CSP blocks external fonts. Medium weight and negative tracking at large sizes give the Lattice headline feel. Figures are tabular everywhere.

### Hierarchy
- **Display** (500, clamp to 67px, 0.95, -0.024em): the one page headline, balanced, max 21ch. 67px is Lattice's measured h1 size. On compact screens it drops to clamp(28px, 7.6vw, 40px) at -0.03em.
- **Headline** (500, 22px, 1.2): panel headings, paired with a count pill.
- **Title** (500, 17px, 1.3): item names on cards; empty-state titles run 18–20px at the same weight.
- **Lead** (400, 18px, 1.5): the supporting sentence beside the headline, max 44ch.
- **Body** (400, 16px, 1.5): messages; check names run 15px/500, details 14px.
- **Label** (600, 13px): item IDs, progress pills; 13px/400 ink-3 for footers and metadata. Never uppercase.

### Named Rules
**The Medium Voice Rule.** Headings use weight 500, not bold. 600 is reserved for small labels and the brand name.

## Layout

A centred shell (max 1440px, 48px/40px padding) under a 72px top bar. The intro is a two-column grid (1.25fr / 1fr, 48px gap) with the headline left and the lead sentence right-aligned to the bottom. Below, a row of actions, then the workspace: the sand feed panel fills the flexible column, the item register sits in a fixed 400px column (440px above 1500px, 340px under 1100px). Under 820px everything stacks to one column, the top bar drops to 60px, and the panel radius drops to 28px.

Spacing runs on a loose 8px base with frequent half-steps: 8–10px between controls, 14px card insets, 24px panel padding, 32px workspace gap, 40–48px page margins.

## Elevation & Depth

Flat. Depth is tonal: sand panels on white, pastel tiles inside sand or white, white cards outlined by a 1px translucent ink hairline. No surface has a drop shadow.

### Shadow Vocabulary
- **Track halo** (`box-shadow: 0 0 0 3px color-mix(in srgb, var(--track-colour) 25%, transparent)`): the soft ring around an item's colour dot.
- **Feed outline separation** (`box-shadow: 0 0 0 1px rgba(0, 0, 0, .35)`): a hairline keeping track outlines legible over bright video. Feed overlays only.
- **Switch knob** (`--knob-shadow`): the one floating element, the theme switch's knob.

### Named Rules
**The Tonal Depth Rule.** Lift is expressed by background tone (white, sand, pastel), never by blur shadows.

## Shapes

Generous, consistent rounding by size class: 8px small, 12px buttons and selects, 14px telemetry tiles and notes, 20px cards and the video viewport, 40px panels, full pills for every tag, count and status. Icons sit in 24px circles on check rows and 56px circles in empty states. Feed overlays are the only tight corners (6px, 3px for detail boxes) because they trace real objects.

## Components

### Buttons
- **Shape:** gently rounded (12px), 44px minimum height, 15px/500 label with an 18px line icon.
- **Primary:** Forest Action Green with mint text; one primary per state (Connect camera, or Start live scan).
- **Secondary:** mint fill with green text (Capture, Open photo).
- **Quiet:** transparent with ink text, 4% ink hover (Clear, Disconnect, Export).
- **Hover / Focus / Active:** colour transitions at 0.18s on the house ease `cubic-bezier(.16, 1, .3, 1)`; press scales to 0.98; focus is a 2px green outline at 3px offset. Disabled is 45% opacity.

### Chips
- **Status pill:** the feed's scan state ("Not scanning", "Live"): an 8px dot on a pill; turns mint/mint-ink when live, with the dot pulsing.
- **Count pill:** teal/teal-ink, 26px tall, 600 weight.
- **Progress pill:** "n of 5" on each card, coloured by the card's state pair.
- **Tag:** olive at 12% on lime, for the experimental marker.

### Cards / Containers
- **Feed panel:** sand, 40px radius, 24px padding, holding a 20px-radius viewport.
- **Item card:** white, 20px radius, 1px hairline. Head holds a sand thumbnail (10px radius), the coloured ID dot, the item title, and the progress pill. A problem card tints its head rose; a passing card tints it mint mixed 55% with white. Five check rows follow, divided by hairlines; a sand foot carries the status line and a collapsed technical disclosure.
- **Empty states:** teal for the empty feed, lime for the empty register, each with a white icon disc.
- **Telemetry tiles:** sand, 14px radius, 13px label over 18px/500 value, hidden in a disclosure.

### Inputs / Fields
- **Select:** white, 1px line-strong border, 12px radius, 44px tall, drawn chevron; hover darkens the border to 32% ink.
- **Toggle:** native checkbox tinted green.

### Navigation
- **Top bar:** 72px, ground colour, hairline bottom border; drawn brand mark (themed fills) plus 19px/600 name left; live clock and theme switch right (19px/500 tabular time in ink, then a 14px ink-3 short date; the date hides at ≤820px). Model or server problems are reported in the feed's status message, not the bar.
- **Theme switch (moon bottle):** a 62×34 pill switch (`role="switch"`). Off: sand-deep track, ground knob with an outlined bottle and an empty crescent. On: teal track, the knob slides right with a slight tilt, turns light mint, the crescent fills and a small star appears. `theme.js` (loaded in the head, so there's no flash) applies a saved choice before first paint; it is stored under `bcrs-theme`.
- **Register tabs:** a sand segmented control, "In view" and "Batch", each with a count pill; the selected tab takes the ground colour. Arrow keys switch tabs.

### Damage meter (top of each item card)
Sits directly under the card head and shares its tint (rose for a problem card, light mint for a passing one). A label, a plain-words note, a 24px/500 percentage, and an 8px pill bar. Exposed as `role="meter"`, named after what it shows. It has two modes, chosen by `trackMeter`:
- **Damage**, when the condition model gives `damage_percent` (0–100) or `damage` (0–1). Level notes "Light wear", "Some damage", "Heavy damage. Check by hand", with the bar in the meter colour. Heavy damage makes the whole item "Needs a look".
- **Crushed-shape confidence**, otherwise, from `probabilities.crushed`. The note says "Model score · not damage severity". It uses level `score`: an ink-3 fill and ink value, never the meter colours, so a shape score never reads as damage.

Damage is never derived from the crushed probability. With neither figure, the bar is hidden and the note repeats the shape row.

Header layout: label, note and value share one baseline row on a wide card. On a card 440px or narrower (a container query, which covers the usual register and phone widths), the label sits beside the value in the top row and the note takes its own full-width line below, so it never squeezes into a narrow column.

### Batch summary, filters and batch rows
- **Summary bar:** a 10px pill split by share into meter-low / meter-some / meter-heavy (look fine, checking, need a look), for whichever tab is open. An average-damage line follows when any item is measured.
- **Filter chips:** "All", "Needs a look", "Look fine", "Checking": sand pills with a coloured dot and a count; the pressed chip inverts to ink on ground. On phones (≤420px) they form a 2×2 grid. Filtering hides cards and rows of other groups. A sand note says when a filter matches nothing.
- **Batch row:** a 16px row tinted by state (rose needs a look, light mint looks fine, light butter checking) with an outlined thumbnail in the item's track colour (a bottle or can glyph when there is no crop), "#NN Type", the first issue in plain words (up to two lines), the source photo, a damage figure (or, without measured damage, the crushed-shape score in ink with a 13px "Crushed-shape confidence" caption, shown only beside a shape score, never beside "—" or a damage figure) and a ground-colour state pill. Click to expand the full checks. On phones the damage figure and pill drop to their own line.
- **Batch toolbar:** the note, then "Export batch" (secondary) and "Clear batch" (quiet) below it.
- **Item heading:** one line, the track-colour dot, "#NN" in ink-2, then the type, with no label stacked above it. Batch rows use the same pattern.
- **Compact view:** a "Compact" chip toggle (teal when on) for the In view list. Cards keep the head and damage meter, the five checks become one row of state icons, and the foot and technical details hide.

### Bulk flow
Photos (several at once) and captured stills are added to the batch automatically, one record per item. Live items are added only when the visitor presses "Add n items to batch"; adding the same live item again updates its record, so one bottle cannot be counted twice. The export includes the batch summary and records.

### Check Row (signature)
A 24px circular icon in the state pair (pass tick, working arc that spins, warn mark, fail cross, unavailable dash, waiting ring), then the check name (15px/500) and a plain-language detail (14px, rose-ink when warn or fail). The icon carries an aria-label for the state.

## Do's and Don'ts

### Do:
- **Do** carry every check state as a pastel pair plus an icon plus a word: mint pass, butter working, rose problem, sand waiting.
- **Do** use Forest Action Green with mint text for the single primary action.
- **Do** keep panels sand at 40px radius, cards white at 20px, buttons at 12px, tags as pills.
- **Do** draw icons as inline SVG sprite symbols (1.8 stroke, round caps, currentColor).
- **Do** self-host every font and asset; the CSP is `default-src 'self'; img-src 'self' blob:; style-src 'self'`.
- **Do** give each tracked item one track colour, used only on its feed outline and its card dot.

### Don't:
- **Don't** use data: images or URLs, external stylesheets, or web-font CDNs; the server CSP blocks them.
- **Don't** add drop shadows to panels or cards; depth is tonal.
- **Don't** set a pastel without its matching ink, or use colour as the only state signal.
- **Don't** let dark mode become the old telemetry console: no near-black ground, mono labels or neon accent. Dark is the same calm world on deep teal-green.
- **Don't** hard-code a colour in a component; every colour is a token with a light and a dark value.
- **Don't** show a damage figure the model did not report.
- **Don't** use track colours as surface fills or for anything other than item identity.
