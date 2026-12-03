# m-spec

Does a Playwright screenshot follow its Figma spec?

`m-spec` compares a Figma export (the spec) with a Playwright screenshot (the implementation) and answers
**DRIFT** or **IN_SPEC**. It is context-aware: the same layout filled with different data is in spec.

It is classical signal processing only (numpy, scipy, pillow). No ML, no OCR, no network.

| Counts as data (IN_SPEC) | Counts as structure (DRIFT) |
|---|---|
| different text and numbers, of any length | a missing or added control, section or column |
| different photos and maps | a block that moved or changed size |
| different chart values and bar lengths | a recoloured container or button |
| more or fewer rows in a list or table | reordered blocks |
| a longer or shorter page tail | a page-wide change of tone (dimming) |

## Install

With Nix flakes:

```sh
nix build            # ./result/bin/m-spec
nix run . -- FIGMA.png PLAYWRIGHT.png
```

Without Nix: Python 3 with `numpy`, `scipy` and `pillow`, then `python mspec.py ...`.

## Use

```sh
m-spec FIGMA.png PLAYWRIGHT.png [--out DIR]
```

- `FIGMA.png` is the spec, for example from the Figma images API. Export it at 1x.
- `PLAYWRIGHT.png` is the implementation. Any device scale factor works; it is resampled to the spec's width.
- Both must show the same logical viewport width. Full-page screenshots are fine, and the two heights may differ.

Exit code: `0` in spec, `1` drift, `2` error. That makes it usable directly in CI:

```sh
m-spec spec.png shot.png --out report || echo "drift, see report/overlay.png"
```

### Output

One JSON object on stdout:

```json
{"verdict": "DRIFT", "score": 16.71,
 "regions": [{"x": 849, "y": 114, "w": 214, "h": 34, "kind": "ink_missing", "score": 8.9}, ...]}
```

- `verdict` is `DRIFT` if at least one region has `score >= 1`.
- `score` is the sum of those regions' scores. Use it to rank pairs, not as a probability.
- `regions` are in the spec's logical pixels. A region with `score < 1` is informational: a difference that was
  classified as data.

| `kind` | Meaning |
|---|---|
| `band_missing`, `band_added` | a horizontal stretch of the page exists on one side only (a section, a row of controls) |
| `ink_missing`, `ink_added` | a text run or small control exists on one side only |
| `moved` | an element is on both sides but in a different place |
| `container`, `recolor`, `control` | a fill differs: a box changed size or colour |
| `picture_missing`, `picture_added`, `picture_moved` | a photo, map or chart slot is gone, new or elsewhere |
| `spacing_missing`, `spacing_added` | blank space between blocks differs |
| `tone` | the whole page is lighter or darker |
| `repeat_*`, `trailing_*`, `wrap_*`, `hug`, `reflow` | data, score 0: list rows, page tail, wrapped lines, a box hugging longer text, a column pushed sideways |

### Overlay

With `--out DIR`, `DIR/overlay.png` shows the spec on the left and the implementation on the right. Red boxes are
drift, grey boxes are differences classified as data.

Different data plus one removed dropdown. Only the dropdown is red; the two extra table rows are grey:

![drift example](docs/example-drift.jpg)

Different photos, titles, tags and prices. In spec:

![in-spec example](docs/example-in-spec.jpg)

## Getting the two images

Figma (needs a personal access token in `FIGMA_TOKEN`):

```sh
url=$(curl -s -H "X-Figma-Token: $FIGMA_TOKEN" \
  "https://api.figma.com/v1/images/$FILE_KEY?ids=$NODE_ID&format=png&scale=1" | jq -r '.images[]')
curl -s -o spec.png "$url"
```

Playwright, at the frame's width:

```python
page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
page.goto(url)
page.screenshot(path="shot.png", full_page=True)
```

## How it works

1. **Normalise.** Both images are brought to one logical width, and a global tone difference is measured and removed.
2. **Average out the text.** Glyphs are fused into one blob per text run, so another string of similar extent looks
   the same.
3. **Neutralise pictures.** Each 16x16 tile is unrolled along a Hilbert curve and the entropy of its step differences
   is measured. High-entropy boxes (photos, maps) become placeholders: only the slot is compared, not the content.
   Charts and bar lists become placeholders too.
4. **Align.** The page is cut into column strips, and each strip is aligned row by row with gap-penalised sequence
   alignment. This absorbs vertical offsets and reports inserted or deleted bands. Bands that repeat their neighbours
   are list rows, which are data.
5. **Pair elements.** Text runs and outlined boxes are matched across the two images by a shared anchor, with width
   free. What stays unpaired is missing, added or moved.
6. **Decide.** Every region gets a score relative to the smallest size that counts for its kind.

The module docstring in `mspec.py` describes each stage in detail, and every threshold is a named constant at the top
of that file.

## Accuracy and limits

Measured on 298 pairs the tool was never tuned on (eight new HTML pages rendered in Firefox and Chromium, and edits
of real screenshots), built to be hard: long wrapping text, low-texture photos, changed card counts, everything at once.

| | Correct |
|---|---|
| Drift called DRIFT | 134 / 139 |
| In-spec called IN_SPEC | 68 / 159 |

So it rarely misses real drift, but on hostile unseen in-spec pages it raises a false alarm more often than not. Read a
DRIFT verdict as "look at the overlay", not as proof; IN_SPEC is the trustworthy answer.

By kind of data change, in-spec pairs pass roughly as follows: same data, other numbers, other textured photos and
more or fewer rows on a page that grows: mostly pass. Other text of similar length, chart values, low-texture photos:
about half. Text that wraps onto more lines, or a different number of cards on a page of the same height: mostly fail.

Known causes of false alarms:

- a different number of cards or rows when the page does not grow, or rows of unequal height
- smooth or product-on-white photos, which do not look high-entropy
- wide column charts
- text that wraps onto a different number of lines, especially on narrow layouts
- gamma or blur differences on dark themes

Known misses:

- controls smaller than about 24 px, and moves under 12 px
- resizing an outlined, unfilled button
- anything drawn on top of a photo or map
- text colour

Other assumptions: constants are tuned for layouts about 1000 to 1440 logical px wide, and a 2x Figma export narrower
than 2000 px is read as 1x. A full-page pair takes about 5 to 20 seconds.

## Development

```sh
nix develop .#web -c python webtest.py      # renders HTML fixtures in Firefox and Chromium, then scores them
```

The fixtures are synthetic pages: Firefox at 1x stands in for the Figma export and Chromium at 2x is the
implementation. Each page is rendered with several data seeds (must be IN_SPEC) and with one DOM mutation at a time
(must be DRIFT).
