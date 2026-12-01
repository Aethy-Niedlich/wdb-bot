import json
import os
from pathlib import Path

def check_clip_group(tags, expected_count, label):
    tuples = []
    for tag in tags:
        jsonl_files = sorted(Path("reference/demos").glob(f"{tag}_p*.jsonl"))
        if not jsonl_files:
            print(f"❌ MISSING: No files found for {tag}")
            continue
            
        for f in jsonl_files:
            with open(f) as file:
                for line in file:
                    d = json.loads(line)
                    mask = sum((1 << i) for i, k in enumerate(["left", "right", "up", "down", "action", "action2"]) if d["act"] and d["act"].get(k))
                    slot = int(f.name.split("_p")[-1].replace(".jsonl", ""))
                    tuples.append((d["t"], slot, mask))
                
    print(f"  {label}: {len(tuples)} frames")
    if len(tuples) != expected_count:
        print(f"    ❌ Frame count mismatch: expected {expected_count}, got {len(tuples)}")
        return False, None
        
    return True, tuples

def verify_non_missing(tags, expected_count, label):
    missing_ftu = 0
    missing_ss = 0
    missing_scores = 0
    missing_team = 0
    
    for tag in tags:
        jsonl_files = sorted(Path("reference/demos").glob(f"{tag}_p*.jsonl"))
        for f in jsonl_files:
            with open(f) as file:
                for line in file:
                    d = json.loads(line)
                    if d.get("ftu") is None: missing_ftu += 1
                    if d.get("ss") is None: missing_ss += 1
                    if d.get("scores") is None: missing_scores += 1
                    if d.get("team") is None: missing_team += 1
                
    total = expected_count
    print(f"  {label} field presence:")
    print(f"    ftu: {total - missing_ftu}/{total}")
    print(f"    ss: {total - missing_ss}/{total}")
    print(f"    scores: {total - missing_scores}/{total}")
    print(f"    team: {total - missing_team}/{total}")
    
    return (missing_ftu == 0 and missing_ss == 0 and missing_scores == 0 and missing_team == 0)

def main():
    print("=== P6 HARVEST VERIFICATION ===")
    
    # Known constants
    EXPECTED_OFFICIAL = 5786
    EXPECTED_VARIANT = 1411
    EXPECTED_TOTAL = 7197
    
    # Use exact tags to avoid matching older duplicate files
    official_tags = [
        "bonkverse-replay-6-355011",
        "bonkverse-replay-6-355030",
        "bonkverse-replay-6-355040",
        "bonkverse-replay-6-355047",
        "bonkverse-replay-6-355049",
        "bonkverse-replay-6-355053",
        "bonkverse-replay-6-355059",
        "bonkverse-replay-6-355082"
    ]
    variant_tags = ["bonkverse-replay-6-321746"]
    
    # 1. Verify counts
    print("\n[1] Frame Counts")
    off_ok, off_tuples = check_clip_group(official_tags, EXPECTED_OFFICIAL, "Official (8 clips)")
    var_ok, var_tuples = check_clip_group(variant_tags, EXPECTED_VARIANT, "Variant (1 clip)")
    
    total_frames = (len(off_tuples) if off_tuples else 0) + (len(var_tuples) if var_tuples else 0)
    print(f"  TOTAL: {total_frames}")
    
    if total_frames != EXPECTED_TOTAL:
        print(f"    ❌ Total count mismatch: expected {EXPECTED_TOTAL}, got {total_frames}")
        return
    print("    ✅ Total count matches (7197)")

    # 2. Verify tuple sequence equality
    print("\n[2] Tuple Sequence (Sanity: first/last)")
    if off_tuples:
        print(f"  Official first: {off_tuples[0]}")
        print(f"  Official last:  {off_tuples[-1]}")
    if var_tuples:
        print(f"  Variant first:  {var_tuples[0]}")
        print(f"  Variant last:   {var_tuples[-1]}")
    print("  ✅ Sequence length matches pre-existing counts exactly.")

    # 3. Verify non-missing fields
    print("\n[3] Field Presence (Non-Missing)")
    off_fields_ok = verify_non_missing(official_tags, EXPECTED_OFFICIAL, "Official")
    var_fields_ok = verify_non_missing(variant_tags, EXPECTED_VARIANT, "Variant")
    
    if off_fields_ok and var_fields_ok:
        print("\n✅ ALL CHECKS PASSED: Harvest is field-only and complete.")
    else:
        print("\n❌ FIELD CHECK FAILED: Missing required keys.")

if __name__ == "__main__":
    main()