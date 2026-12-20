# Labeling Guidelines — Own Phone-Photo Test Set

These rules were used to label the 209 photographs in `labeled_test_set/`.
One photo = one class; the class is recorded both by the folder it lives in and in
`data/test_labels.csv`.

## The seven classes (exact strings)

| Class ID | `class_name` | Definition |
|---:|---|---|
| 0 | `ballet_flat` | Flat, ballet-inspired shoe |
| 1 | `boat_shoe` | Boat shoe / deck shoe style |
| 2 | `boot` | Boot, including the agreed range of boot heights |
| 3 | `brogue` | Shoe identified by brogue-style decorative perforations and construction |
| 4 | `clog` | Clog-style footwear |
| 5 | `sandal` | Open sandal footwear |
| 6 | `sneaker` | Athletic or casual sneaker |

## Rules applied

1. One image gets exactly one class.
2. Label the footwear type shown — not the brand, colour, material or intended activity.
3. Several shoes of the same class in one photo → keep if the class is clear.
4. Several different classes and unclear main subject → review, then exclude if ambiguous.
5. Shoe too small, heavily occluded, blurred or ambiguous to label reliably → review, then exclude.
6. Never guess a class from a filename.
7. A class is never forced onto an image to increase its count.
8. Keep an audit trail for every excluded image and its reason (not kept in the test set).

## Folder → label mapping

```text
labeled_test_set/ballet_flat/*.jpg  → ballet_flat
labeled_test_set/boat_shoe/*.jpg    → boat_shoe
labeled_test_set/boot/*.jpg         → boot
labeled_test_set/brogue/*.jpg       → brogue
labeled_test_set/clog/*.jpg         → clog
labeled_test_set/sandal/*.jpg       → sandal
labeled_test_set/sneaker/*.jpg      → sneaker
```

`data/test_labels.csv` is the authoritative list:

```csv
image_id,filename,class_name,status,notes
P001,20261216_202725.jpg,boot,confirmed,
```

Allowed `class_name` values are exactly the seven strings above.
`status = confirmed` for all 209 rows.

## Labeled examples (how ambiguous cases were handled)

These four real test photos show the rules applied in practice (README §4.3 has the images):

| `image_id` | File | Ambiguity | Rule applied → label |
|---|---|---|---|
| P015 | `sneaker/20261216_203555.jpg` | Gold sneaker-like shoe with a fur collar — could be read as a boot or a clog | Footwear type of the shoe itself: low cut, laces, thick rubber sole → `sneaker` (rule 2: type, not the material or the trim) |
| P016 | `sneaker/20261216_203559.jpg` | Same physical shoe as P015, shot again a few seconds later (close-up, another angle) | Kept as a separate test photo (repeated views of one shoe are not removed); same class → `sneaker` |
| P044 | `boat_shoe/20261216_204418.jpg` | Brown croc-embossed loafer with a moccasin-style stitched toe — could be read as a brogue or a clog | Moccasin-style stitched toe, low rubber sole, strap → `boat_shoe` (rule 2: label the style, not the pattern or brand) |
| P136 | `brogue/20261216_210923.jpg` | Brown lace-up ankle boot with brogue perforations — could be read as a `boot` | Brogue-style decorative perforations and construction define the class → `brogue` (the height does not override the perforations) |

Note on near-duplicates in the test set: P015 and P016 show the same shoe a few seconds
apart, so the 209 photos are not 209 independent shoes. The paired bootstrap resamples
the 209 photos as individual indices (the plan's procedure); no cluster-level
sensitivity analysis was done.

## Special cases recorded for this test set

- **4 cropped copies kept as-is** (flagged `cropped_copy = yes` in `data/test_manifest.csv`):
  `P197` (`sneaker/20261216_212925(1).jpg`), `P199` (`boot/20261216_213113(1).jpg`),
  `P200` (`clog/20261216_213309(1).jpg`), `P201` (`clog/20261216_213311(1).jpg`).
  Decision: kept in the test set (2026-12-20).
- **Class distribution is uneven** (boot 64, sneaker 36, brogue 28, ballet_flat 26,
  clog 25, boat_shoe 20, sandal 10). No relabeling was done to balance it;
  the metric is macro-F1, which gives all classes equal weight.

## Audit trail

`data/test_manifest.csv` records for every image: `image_id`, `filename`,
`class_name`, `relative_path`, `width`, `height`, `file_size_bytes`, `sha256`,
`exif_present`, `cropped_copy`. Use it to verify the test set has not changed
(see `docs/test_set_freeze.md`).
