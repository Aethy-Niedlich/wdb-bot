import json
import subprocess
import numpy as np
from wdb.obs import ObsBuilder

def test_parity():
    print("--- Testing obs.py vs obs.mjs parity ---")
    
    # Load 100 frames from the demo
    frames = []
    with open("reference/demos/321746_p14.jsonl") as f:
        for _ in range(100):
            frames.append(json.loads(f.readline()))
            
    with open("WDB_live_map.json") as f:
        map_data = json.load(f)
        
    builder = ObsBuilder()
    
    for idx, frame in enumerate(frames):
        state = {
            "discs": [None]*14 + [frame["obs"]],
            "physics": {
                "shapes": map_data["physics"]["shapes"],
                "fixtures": map_data["physics"]["fixtures"],
                "bodies": [{"p": [frame["ball"]["x"], frame["ball"]["y"]], "lv": [frame["ball"]["vx"], frame["ball"]["vy"]], "a": frame["ball"]["a"], "av": frame["ball"]["av"], "s": {"n": "DeathBall", "d": True}}]
                          + [{"p": [o["x"], o["y"]], "lv": [o["vx"], o["vy"]], "a": 0, "av": 0, "s": {"r": 1.0}} for o in frame["others"]],
                "ss": map_data["physics"].get("ss", [])
            },
            "capZones": frame["capZones"],
            "rl": frame["rl"],
            "ftu": -1
        }
        state["discs"][14].update({"x": frame["obs"]["x"], "y": frame["obs"]["y"], "xv": frame["obs"]["vx"], "yv": frame["obs"]["vy"], "team": frame.get("team", 2), "a1a": 1000})
        
        py_obs = builder.build(state, ego_slot=14)
        
        # Run Node parity script
        proc = subprocess.run(["node", "reference/obs_parity.mjs"], input=json.dumps({"state": state, "egoSlot": 14, "prevAction": 0}), capture_output=True, text=True)
        if proc.returncode != 0:
            print("Node error:", proc.stderr)
            return
            
        js_obs = np.array(json.loads(proc.stdout), dtype=np.float32)
        
        # Compare
        diff = np.abs(py_obs - js_obs)
        max_diff = np.max(diff)
        if max_diff > 1e-6:
            print(f"MISMATCH at frame {idx}! Max diff: {max_diff}")
            bad_idx = np.where(diff > 1e-6)[0]
            for i in bad_idx:
                print(f"  Dim {i}: Py={py_obs[i]:.6f}, JS={js_obs[i]:.6f}")
            return

    print("SUCCESS: obs.py and obs.mjs match perfectly across 100 frames.")

if __name__ == "__main__":
    test_parity()