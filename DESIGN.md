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
rounded:
  sm: "8px"
  btn: "12px"
  tile: "14px"
  card: "20px"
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
- White ground, sand panels, deep teal ink; no dark chrome outside the video itself.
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
- **Top bar:** 72px, white, hairline bottom border; drawn brand mark plus 19px/600 name left, live clock right (19px/500 tabular time in ink, then a 14px ink-3 short date; the date hides at ≤820px). Model or server problems are reported in the feed's status message, not the bar.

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
- **Don't** reintroduce the dark telemetry console, mono labels or a neon accent around the feed.
- **Don't** use track colours as surface fills or for anything other than item identity.
