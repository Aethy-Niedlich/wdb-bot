# Contract A v3.2.1 -- action codec + steering (strict implementer).
# Raw engine mask is 6-bit (0..63):
#   bit 0 = left (1), bit 1 = right (2), bit 2 = up (4), bit 3 = down (8),
#   bit 4 = heavy (16), bit 5 = grapple (32).
# +y is DOWN: up is the -y direction.
# Null safety (rule 1): `or` defaults are banned where 0 is valid; use
# `default if v is None else v`.
# Dedupe (seat handoff, P9 cycle): apply_shrink lives ONLY in map_parser.py
# (MiniMax M3.1-Flash implementation, GLM-5.3 maintained). This module keeps
# codec + steering only. OBSERVED_MASKS pin awaits P9 derive_vocab.py output.

# Frozen joint vocab: the 26 observed masks, sorted ascending; vocab ID = index
# (0..25). Categorical capacity is 32; IDs 26..31 are unmapped and rejected.
# Bit 5 (grapple, value 32) is in the vocab. This tuple is the single edit
# point if the dataset pin enumerates a different set.
OBSERVED_MASKS = (0, 1, 2, 4, 5, 6, 8, 9, 10,
                  16, 17, 18, 20, 21, 22, 24, 25, 26,
                  32, 33, 34, 36, 37, 38, 40, 48)

_MASK_TO_VOCAB = {mask: vocab_id for vocab_id, mask in enumerate(OBSERVED_MASKS)}


def vocab_to_mask(vocab_id):
    """Vocab ID (0..25) -> raw 6-bit mask (0..63). Rejects invalid IDs."""
    if not isinstance(vocab_id, int) or not 0 <= vocab_id < len(OBSERVED_MASKS):
        raise ValueError(
            f"invalid vocab_id {vocab_id!r}: expected int in [0, {len(OBSERVED_MASKS) - 1}]"
        )
    return OBSERVED_MASKS[vocab_id]


def mask_to_vocab(mask):
    """Raw 6-bit mask (0..63) -> vocab ID (0..25).

    Mask 0 (no input) is valid, so there is no or-default: any mask outside
    the frozen 26-mask vocab is rejected instead of silently remapped.
    """
    if not isinstance(mask, int) or not 0 <= mask <= 63:
        raise ValueError(f"invalid mask {mask!r}: expected int in [0, 63]")
    if mask not in _MASK_TO_VOCAB:
        raise ValueError(f"mask {mask} is not in the frozen 26-mask vocab")
    return _MASK_TO_VOCAB[mask]


def steering_to_mask(move_dir, jump_dir, heavy, grapple):
    """Steering tuple -> raw 6-bit mask.

    move_dir: -1 left, 0 none, 1 right (bits 0/1).
    jump_dir: -1 up, 0 none, 1 down. +y is DOWN, so up (-y) is bit 2 and
    down (+y) is bit 3.
    heavy -> bit 4, grapple -> bit 5.
    """
    move_dir = 0 if move_dir is None else move_dir
    jump_dir = 0 if jump_dir is None else jump_dir
    heavy = False if heavy is None else heavy
    grapple = False if grapple is None else grapple
    if move_dir not in (-1, 0, 1):
        raise ValueError(f"invalid move_dir {move_dir!r}: expected -1, 0 or 1")
    if jump_dir not in (-1, 0, 1):
        raise ValueError(f"invalid jump_dir {jump_dir!r}: expected -1, 0 or 1")
    mask = 0
    if move_dir == -1:
        mask |= 1  # bit 0: left
    elif move_dir == 1:
        mask |= 2  # bit 1: right
    if jump_dir == -1:
        mask |= 4  # bit 2: up (-y; +y is DOWN)
    elif jump_dir == 1:
        mask |= 8  # bit 3: down (+y)
    if heavy:
        mask |= 16  # bit 4: heavy
    if grapple:
        mask |= 32  # bit 5: grapple
    return mask
