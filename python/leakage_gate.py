import numpy as np
import json
from wdb.data import BCDataset
from wdb.obs import ObsBuilder

def run_leakage_gate(demo_dir="reference/demos"):
    print("--- Running Leakage Gate (Pure NumPy) ---")
    
    ds = BCDataset(demo_dir).load()
    if len(ds.clips) == 0:
        print("No clips found!")
        return
        
    # Use the official map clip
    clip = next((c for c in ds.clips if c.tag == "355040"), ds.clips[0])
    slot = clip.slots[0]
    frames = clip.frames[slot]
    
    X = []
    y = []
    
    with open("WDB_live_map.json") as f:
        map_data = json.load(f)
        
    builder = ObsBuilder()
    
    for f in frames:
        if f.act_mask is None: continue
        
        # Build complete bodies array (map + dynamic)
        map_bodies = map_data["physics"].get("bodies", [])
        ball_body = {"p": [f.ball["x"], f.ball["y"]], "lv": [f.ball["vx"], f.ball["vy"]], "a": f.ball["a"], "av": f.ball["av"], "s": {"n": "DeathBall", "d": True}}
        other_bodies = [{"p": [o["x"], o["y"]], "lv": [o["vx"], o["vy"]], "a": 0, "av": 0, "s": {"r": 1.0}} for o in f.others]
        
        state = {
            "discs": [None]*14 + [f.obs_raw],
            "physics": {
                "shapes": map_data["physics"]["shapes"],
                "fixtures": map_data["physics"]["fixtures"],
                "bodies": map_bodies + [ball_body] + other_bodies, # PASS ALL BODIES
                "ss": map_data["physics"].get("ss", [])
            },
            "capZones": f.capzones, "rl": f.rl, "ftu": -1
        }
        state["discs"][14].update({"x": f.obs_raw["x"], "y": f.obs_raw["y"], "xv": f.obs_raw["vx"], "yv": f.obs_raw["vy"], "team": f.team or 2, "a1a": 1000})
        
        obs = builder.build(state, ego_slot=14, prev_action_mask=0)
        X.append(obs)
        y.append(f.act_mask)
        
    X = np.array(X)
    y = np.array(y)
    n_samples = len(X)
    
    print(f"Testing {n_samples} frames for input leakage...")
    bit_names = ["left", "right", "up", "down", "heavy", "grapple"]
    flagged = []
    
    for bit_idx in range(6):
        bit_name = bit_names[bit_idx]
        y_bit = (y & (1 << bit_idx)) > 0
        
        if y_bit.sum() == 0 or y_bit.sum() == n_samples:
            print(f"  Bit {bit_name}: constant ({y_bit[0]}), skipping.")
            continue
            
        best_acc = 0.0
        best_feat = -1
        
        # Test every feature as a simple threshold
        for feat_idx in range(X.shape[1]):
            col = X[:, feat_idx]
            for pct in [25, 50, 75]:
                thresh = np.percentile(col, pct)
                pred = col > thresh
                acc = (pred == y_bit).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_feat = feat_idx
                    
        if best_acc > 0.98:
            print(f"  🚨 LEAKAGE DETECTED: Bit '{bit_name}' predicted by 'f{best_feat}' with {best_acc*100:.1f}% accuracy!")
            flagged.append(bit_name)
        else:
            print(f"  Bit {bit_name}: max 1D accuracy {best_acc*100:.1f}% (Safe).")
            
    if len(flagged) == 0:
        print("\nSUCCESS: No leakage detected. Safe to proceed to BC.")
    else:
        print(f"\nFAILED: Leakage detected in bits: {flagged}")

if __name__ == "__main__":
    run_leakage_gate()