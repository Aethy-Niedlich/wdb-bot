# ---------------------------------------------------------------------------
# REPO ENTRY -- map_parser.py
# Contract A v3.2.1 (P8 version tag).
# Author: MiniMax M3.1-Flash -- bakeoff deliverable (code-tied entry, seated
#         bench/backup; this module enters the repo with attribution per
#         Aethy's seat-handoff decision).
# Maintainer: GLM-5.3 -- maintenance rules: re-gate/rework vs v3.2.1 only,
#         no refactors, no signature changes, null-safety everywhere 0 is
#         valid. No rework until Wave 0 freeze signs.
# OPEN (for CG ticket): shrink_val=None with a matching shape type raises
#         ValueError here; the superseded action_codec copy returned
#         original_dim unchanged. Canonical no-match semantics to be pinned
#         before any rework (recommendation: None -> return original_dim,
#         mirroring W(S) = false). W(S) itself (FIRST entry with
#         idx === shapeIdx) is caller-side; confirm that stays in
#         map_parser scope in the CG ticket.
# Implementation below is MiniMax M3.1-Flash's, unmodified.
# ---------------------------------------------------------------------------
"""Map parser helpers for the WDB-BOT contract.

Contract A v3.2.1, DECISIONS.md sec. 1 "ss shrink" (engine fact, verified).

  W(S) returns the FIRST matching shrink entry for shape type S, else false.
  The shrink value REPLACES the dimension; it is never multiplied into the
  original dimension.

    bx -> half-width = ss / 2      (the half-height h is NOT shrunk)
    ci -> radius     = ss

Null safety (Contract A sec. 3): no `||` / `or` defaults where 0 is a valid
value.  A dimension of 0 is a valid box half-width / circle radius, so the
no-match path returns original_dim untouched rather than substituting a
default through truthiness.
"""

# Frozen shrink table: W(S) scans this in order and takes the FIRST entry
# whose shape type matches S.
SHRINK_RULES = (
    ("bx", "half_w"),  # half-width = ss/2, h not shrunk
    ("ci", "radius"),  # radius = ss
)


def apply_shrink(shape_type, original_dim, shrink_val):
    """Apply the W(S) shrink rule to one dimension of a shape.

    shape_type:  'bx' or 'ci' (any other type has no shrink entry -> no shrink)
    original_dim: the dimension being replaced: half_w for 'bx', radius for 'ci'
    shrink_val:  ss, the shrink size

    Returns the replacement dimension: ss/2 for 'bx', ss for 'ci', and
    original_dim unchanged when W(S) finds no matching entry.
    """
    rule = None
    for entry_type, rule_kind in SHRINK_RULES:
        if entry_type == shape_type:
            rule = rule_kind
            break

    if rule is None:
        # W(S) -> false: this shape type is not shrunk.
        return original_dim

    if shrink_val is None:
        raise ValueError("shrink_val (ss) is required when a shrink entry matches")

    if rule == "half_w":
        # REPLACE the half-width with ss/2; never multiply the original.
        return shrink_val / 2.0
    # 'radius': REPLACE the radius with ss; never multiply the original.
    return shrink_val
