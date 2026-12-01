#!/usr/bin/env python3
"""P9: derive the observed action-mask vocabulary from harvested demos.

Contract A v3.2.1 (P8 version tag). Zero-dependency: Python stdlib only.
Read-only: this script modifies nothing.

Reads reference/demos/*.jsonl (default; override with argv[1]) and prints,
in order:

  1. one line per clip (sorted by filename): the frame denominator, frames
     with an applied mask, distinct masks in that clip, and the
     no_field / invalid / unusable counts;
  2. totals across clips;
  3. the sorted distinct applied masks over all clips (derived vocabulary);
  4. the distinct count;
  5. `count == 26` and `mask 32 present` (bit 5 = grapple), plus the subset
     of masks with bit 5 set.

Usage: python derive_vocab.py [demos_dir]    (default: reference/demos)

Frame-format assumptions (MASK_KEYS is the single edit point if the
harvester's schema differs; Qwen reviews this pin before any run):

  * one JSON object per line; a line may instead be a JSON array of frame
    objects (null elements are guarded, Contract A sec. 3);
  * the applied input is the integer at the first MASK_KEYS key present on
    the frame; if that value is a dict, the same key scan is applied one
    level inside it; array/bit-struct encodings are reported invalid;
  * a mask of 0 is VALID data -- never defaulted, never skipped (Contract A
    null-safety rule 1); a present-but-null field counts as no_field;
  * bools are not masks (Python bool is an int subclass -- excluded
    explicitly); floats and ints outside 0..63 count as invalid;
  * a clip header line without a mask field surfaces as no_field=1; if the
    harvester emits header lines, handle that in the harvest, not here.

Exit codes: 0 = report printed; 1 = no *.jsonl found, or no masks at all
(the pin question cannot be answered).
"""

import json
import sys
from pathlib import Path

# Candidate field names for the per-frame applied input mask, in priority
# order: the first key PRESENT on a frame wins, even if its value is
# unusable (that is surfaced, not papered over).
MASK_KEYS = ("mask", "applied_mask", "input_mask", "action_mask",
             "flags", "input", "inputs", "action")

MIN_MASK = 0
MAX_MASK = 63


def _read_int_mask(value):
    """Return the mask if value is a valid raw 6-bit mask int, else None.

    Bool is excluded explicitly (bool is an int subclass); 0 is a VALID
    mask and is returned as data, never defaulted.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not MIN_MASK <= value <= MAX_MASK:
        return None
    return value


def extract_mask(frame):
    """Return (status, mask) for one frame dict.

    status is 'ok', 'no_field' or 'invalid'; mask is an int iff status is
    'ok'. Null-safe: a present-but-null field is 'no_field', not 0.
    """
    for key in MASK_KEYS:
        if key not in frame:
            continue
        value = frame[key]
        if value is None:
            return "no_field", None
        if isinstance(value, dict):
            for inner_key in MASK_KEYS:
                if inner_key not in value:
                    continue
                inner = value[inner_key]
                if inner is None:
                    return "no_field", None
                mask = _read_int_mask(inner)
                return ("ok", mask) if mask is not None else ("invalid", None)
            return "no_field", None
        mask = _read_int_mask(value)
        return ("ok", mask) if mask is not None else ("invalid", None)
    return "no_field", None


def process_clip(path):
    """Parse one clip file; return per-clip stats (denominator etc.)."""
    stats = {
        "clip": path.name,
        "denominator": 0,   # frame records seen
        "with_mask": 0,     # frames carrying a valid applied mask
        "distinct": 0,      # filled at the end
        "no_field": 0,      # frames with no usable mask field
        "invalid": 0,       # mask present but not an int in 0..63
        "unusable": 0,      # unparseable lines, null / non-dict records
        "masks": set(),
        "first_frame_keys": None,
    }
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                stats["unusable"] += 1
                continue
            frames = record if isinstance(record, list) else [record]
            for frame in frames:
                if not isinstance(frame, dict):
                    stats["unusable"] += 1
                    continue
                stats["denominator"] += 1
                if stats["first_frame_keys"] is None:
                    stats["first_frame_keys"] = sorted(frame.keys())
                status, mask = extract_mask(frame)
                if status == "ok":
                    stats["with_mask"] += 1
                    stats["masks"].add(mask)
                elif status == "no_field":
                    stats["no_field"] += 1
                else:
                    stats["invalid"] += 1
    stats["distinct"] = len(stats["masks"])
    return stats


def main(argv):
    demos_dir = Path(argv[1]) if len(argv) > 1 else Path("reference/demos")
    files = sorted(demos_dir.glob("*.jsonl"))
    if not files:
        print(f"ERROR: no *.jsonl files under {demos_dir}")
        return 1

    all_masks = set()
    totals = {"denominator": 0, "with_mask": 0, "no_field": 0,
              "invalid": 0, "unusable": 0}

    for path in files:
        stats = process_clip(path)
        all_masks |= stats["masks"]
        for name in totals:
            totals[name] += stats[name]
        print(
            f"clip {stats['clip']}: denominator={stats['denominator']} "
            f"with_mask={stats['with_mask']} distinct={stats['distinct']} "
            f"no_field={stats['no_field']} invalid={stats['invalid']} "
            f"unusable={stats['unusable']}"
        )
        if stats["denominator"] > 0 and stats["with_mask"] == 0:
            print(f"WARNING: clip {stats['clip']} yielded no masks; "
                  f"first-frame keys: {stats['first_frame_keys']}")

    print(f"clips: {len(files)}")
    print(f"frames (denominator): {totals['denominator']}")
    print(f"frames with mask: {totals['with_mask']}")
    print(f"no_field: {totals['no_field']}  invalid: {totals['invalid']}  "
          f"unusable: {totals['unusable']}")

    if not all_masks:
        print("ERROR: no applied masks found in any clip (check MASK_KEYS "
              "against the printed first-frame keys)")
        return 1

    masks = sorted(all_masks)
    print(f"sorted distinct applied masks: {masks}")
    print(f"count: {len(masks)}")
    print(f"count == 26: {len(masks) == 26}")
    print(f"mask 32 present: {32 in all_masks}")
    print(f"masks with bit 5 (grapple) set: {[m for m in masks if m & 32]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
