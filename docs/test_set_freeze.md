# Test Set Freeze — `test-set-v1`

**Status:** FROZEN — do not modify images, labels or manifest after this point.

## What is frozen

| Artifact | Content | Rows |
|---|---|---:|
| `labeled_test_set/` | 209 own smartphone photographs, one subfolder per class | 209 images |
| `data/test_labels.csv` | `image_id,filename,class_name,status,notes` | 209 |
| `data/test_manifest.csv` | `image_id,filename,class_name,relative_path,width,height,file_size_bytes,sha256,exif_present,cropped_copy` | 209 |
| `docs/labeling_guidelines.md` | Labeling rules used for the test set | — |

## Freeze commit and tag

| Field | Value |
|---|---|
| Freeze commit | `771abfa36d5e4b21cbaf30a7a6104a93e5d9d778` (initial test-set commit) |
| Tag | `test-set-v1` → points to the commit that contains the frozen test set |
| Branch | `main` |
| Repository | https://github.com/KDindin/shoe_classification_project |

**Note:** the commit `771abfa` is the commit that first contained `labeled_test_set/`, `data/test_labels.csv` and `data/test_manifest.csv`. The tag `test-set-v1` identifies the frozen version. Any later documentation-only commits do not change the frozen test data; the manifest hashes are the authoritative integrity record.

## Class counts at freeze

| Class | Images |
|---|---:|
| `boot` | 64 |
| `sneaker` | 36 |
| `brogue` | 28 |
| `ballet_flat` | 26 |
| `clog` | 25 |
| `boat_shoe` | 20 |
| `sandal` | 10 |
| **Total** | **209** |

## Reviews completed before freeze

| Review | Result | Date |
|---|---|---|
| Manual labeling (one class per photo, folder = class) | 209 / 209 labeled, all `confirmed` | 2026-12-19 |
| Exact duplicate check (SHA-256) | 0 duplicates (209 distinct hashes) | 2026-12-19 |
| Near-duplicate review (burst shots, repeated views) | Reviewed manually — no duplicates removed; cropped copies kept as-is (decision 2026-12-20) | 2026-12-20 |
| Privacy review | Done — see §15 of README; no GPS metadata present (0 / 209) | 2026-12-20 |
| Cropped-copy decision | 4 cropped copies (`cropped_copy = yes`) kept as-is in the test set | 2026-12-20 |

## Integrity check procedure

```bash
# From the repository root with Python + pandas installed:
python - <<'EOF'
import hashlib, pandas as pd
from pathlib import Path
m = pd.read_csv("data/test_manifest.csv")
bad = [r.filename for r in m.itertuples()
       if hashlib.sha256(Path(r.relative_path).read_bytes()).hexdigest() != r.sha256]
print("rows:", len(m), "hash mismatches:", len(bad))
EOF
```

A fresh clone of the tagged commit must show **209 files** in `labeled_test_set/` and **0 hash mismatches** against `data/test_manifest.csv`.

## What must NOT change from now on

- `labeled_test_set/` images (bytes, filenames, class folders)
- `data/test_labels.csv`
- `data/test_manifest.csv`

The frozen test set is evaluated **once** at the end. If a genuine annotation problem is discovered, it is documented transparently — not silently fixed.
