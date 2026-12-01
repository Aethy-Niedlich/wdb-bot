/**
 * Canonical Action Codec - vocab.v2
 *
 * Ticket: CG-1
 * Role: Mechanics Programmer (Co-Driver)
 *
 * Converts between:
 *   - MultiDiscrete([3, 3, 2, 2]) action tuples
 *   - 6-bit engine bitmasks (0..63)
 *   - Canonical action IDs (0..35)
 *
 * Canonical ordering:
 *   move_dir -> jump_dir -> heavy -> grapple
 *
 * No external dependencies.
 */

export const N_ACTIONS = 36;
export const VOCAB_VERSION = 2;


/**
 * Validate an integer while explicitly rejecting booleans
 * and non-integer JavaScript values.
 */
function validateInteger(value, name) {
    if (!Number.isInteger(value)) {
        throw new Error(`${name} must be an integer, got ${value}`);
    }
}


/**
 * Validate that a mask fits within the 6-bit engine bitmask.
 */
function validateMask(mask) {
    validateInteger(mask, "mask");

    if (mask < 0 || mask > 63) {
        throw new Error(`mask must be between 0 and 63, got ${mask}`);
    }
}


/**
 * Canonicalize a raw engine mask.
 *
 * Simultaneous opposing inputs are interpreted as neutral:
 *   left + right -> neutral
 *   up + down -> neutral
 */
function canonicalizeMask(mask) {
    validateMask(mask);

    // Horizontal axis.
    const left = Boolean(mask & 1);
    const right = Boolean(mask & 2);

    let moveDir;

    if (left && right) {
        moveDir = 1;
    } else if (left) {
        moveDir = 0;
    } else if (right) {
        moveDir = 2;
    } else {
        moveDir = 1;
    }

    // Vertical axis.
    const up = Boolean(mask & 4);
    const down = Boolean(mask & 8);

    let jumpDir;

    if (up && down) {
        jumpDir = 1;
    } else if (down) {
        jumpDir = 0;
    } else if (up) {
        jumpDir = 2;
    } else {
        jumpDir = 1;
    }

    // Attack inputs.
    const heavy = Number(Boolean(mask & 16));
    const grapple = Number(Boolean(mask & 32));

    return tuple_to_mask([moveDir, jumpDir, heavy, grapple]);
}


/**
 * Convert a MultiDiscrete action tuple into a 6-bit engine mask.
 *
 * Tuple:
 *   [move_dir, jump_dir, heavy, grapple]
 *
 * Movement:
 *   0 = left  (bit 0)
 *   1 = neutral
 *   2 = right (bit 1)
 *
 * Jump:
 *   0 = down  (bit 3)
 *   1 = neutral
 *   2 = up    (bit 2)
 *
 * Attacks:
 *   heavy   = bit 4
 *   grapple = bit 5
 */
export function tuple_to_mask(actionTuple) {
    if (!Array.isArray(actionTuple) || actionTuple.length !== 4) {
        throw new Error(
            "actionTuple must be an array of exactly 4 integers"
        );
    }

    const [moveDir, jumpDir, heavy, grapple] = actionTuple;

    const values = [
        ["move_dir", moveDir, 3],
        ["jump_dir", jumpDir, 3],
        ["heavy", heavy, 2],
        ["grapple", grapple, 2],
    ];

    for (const [name, value, limit] of values) {
        validateInteger(value, name);

        if (value < 0 || value >= limit) {
            throw new Error(
                `${name} must be in range 0..${limit - 1}, got ${value}`
            );
        }
    }

    // Horizontal movement.
    let mask = 0;

    if (moveDir === 0) {
        mask |= 1;
    } else if (moveDir === 2) {
        mask |= 2;
    }

    // Vertical movement.
    if (jumpDir === 0) {
        mask |= 8;
    } else if (jumpDir === 2) {
        mask |= 4;
    }

    // Attack inputs.
    if (heavy === 1) {
        mask |= 16;
    }

    if (grapple === 1) {
        mask |= 32;
    }

    return mask;
}


/**
 * Convert a raw 6-bit engine mask into a canonical action tuple.
 *
 * Opposing horizontal or vertical inputs are canonicalized to neutral.
 */
export function mask_to_tuple(mask) {
    const canonicalMask = canonicalizeMask(mask);

    // Horizontal movement.
    let moveDir;

    if (canonicalMask & 1) {
        moveDir = 0;
    } else if (canonicalMask & 2) {
        moveDir = 2;
    } else {
        moveDir = 1;
    }

    // Vertical movement.
    let jumpDir;

    if (canonicalMask & 8) {
        jumpDir = 0;
    } else if (canonicalMask & 4) {
        jumpDir = 2;
    } else {
        jumpDir = 1;
    }

    const heavy = Number(Boolean(canonicalMask & 16));
    const grapple = Number(Boolean(canonicalMask & 32));

    return [moveDir, jumpDir, heavy, grapple];
}


/**
 * Generate the canonical vocabulary in deterministic ordering:
 *
 *   move_dir -> jump_dir -> heavy -> grapple
 *
 * The array is frozen to protect default ID mappings from accidental
 * modification.
 */
const canonicalVocab = [];

for (let moveDir = 0; moveDir < 3; moveDir++) {
    for (let jumpDir = 0; jumpDir < 3; jumpDir++) {
        for (let heavy = 0; heavy < 2; heavy++) {
            for (let grapple = 0; grapple < 2; grapple++) {
                canonicalVocab.push(
                    tuple_to_mask([moveDir, jumpDir, heavy, grapple])
                );
            }
        }
    }
}

export const CANONICAL_VOCAB = Object.freeze(canonicalVocab);


/**
 * Resolve and validate a canonical vocabulary.
 */
function resolveVocab(vocab) {
    const activeVocab = vocab == null ? CANONICAL_VOCAB : vocab;

    if (!Array.isArray(activeVocab)) {
        throw new Error("vocab must be an array of canonical masks");
    }

    if (activeVocab.length === 0) {
        throw new Error("vocab must contain at least one action mask");
    }

    for (let index = 0; index < activeVocab.length; index++) {
        const mask = activeVocab[index];

        validateMask(mask);

        if (canonicalizeMask(mask) !== mask) {
            throw new Error(
                `vocab[${index}] = ${mask} is not a canonical action mask`
            );
        }
    }

    return activeVocab;
}


/**
 * Convert an action ID into its corresponding engine mask.
 *
 * With no custom vocabulary, valid IDs are 0..35.
 * With a custom vocabulary, valid IDs are 0..vocab.length-1.
 */
export function id_to_mask(actionId, vocab = null) {
    validateInteger(actionId, "action_id");

    const activeVocab = resolveVocab(vocab);

    if (actionId < 0 || actionId >= activeVocab.length) {
        throw new Error(
            `action_id must be in range 0..${activeVocab.length - 1}, ` +
            `got ${actionId}`
        );
    }

    return activeVocab[actionId];
}


/**
 * Convert a raw engine mask into a canonical action ID.
 *
 * First, opposing inputs are canonicalized.
 *
 * Custom vocabulary behavior:
 *   strict=true:
 *     Throw an Error if the canonicalized mask is missing.
 *
 *   strict=false:
 *     Apply deterministic fallback:
 *       1. Try removing grapple.
 *       2. Try removing heavy.
 *       3. Try removing both grapple and heavy.
 *       4. Try the fully neutral mask (0).
 *       5. If none exist, use vocabulary index 0.
 *
 * This guarantees a deterministic valid vocabulary index whenever
 * the vocabulary contains at least one entry.
 */
export function mask_to_id(mask, vocab = null, strict = false) {
    validateMask(mask);

    if (typeof strict !== "boolean") {
        throw new Error("strict must be a boolean");
    }

    const activeVocab = resolveVocab(vocab);
    const canonicalMask = canonicalizeMask(mask);

    // Exact match.
    const exactIndex = activeVocab.indexOf(canonicalMask);

    if (exactIndex !== -1) {
        return exactIndex;
    }

    if (strict) {
        throw new Error(
            `Canonicalized mask ${canonicalMask} is missing from vocab`
        );
    }

    // Deterministic fallback candidates.
    const fallbackMasks = [
        canonicalMask & ~32, // Remove grapple.
        canonicalMask & ~16, // Remove heavy.
        canonicalMask & ~48, // Remove both.
        0,                   // Fully neutral action.
    ];

    for (const fallbackMask of fallbackMasks) {
        const fallbackIndex = activeVocab.indexOf(fallbackMask);

        if (fallbackIndex !== -1) {
            return fallbackIndex;
        }
    }

    // Guaranteed fallback for any non-empty vocabulary.
    return 0;
}


/**
 * Convert an action ID directly into a canonical MultiDiscrete tuple.
 */
export function id_to_tuple(actionId, vocab = null) {
    return mask_to_tuple(id_to_mask(actionId, vocab));
}


/**
 * Convert a MultiDiscrete tuple directly into a canonical action ID.
 */
export function tuple_to_id(actionTuple, vocab = null) {
    const mask = tuple_to_mask(actionTuple);
    return mask_to_id(mask, vocab, false);
}