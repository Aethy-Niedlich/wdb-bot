import json
import subprocess
import numpy as np
import math
from wdb.obs import ObsBuilder

def test_c2_oracle():
    print("--- C2 Oracle Agreement Test ---")
    
    # 1. Load a known state from the demo
    with open("reference/demos/321746_p14.jsonl") as f:
        frame = json.loads(f.readline())
        
    # 2. Reconstruct a minimal state dict
    # (Note: we need the map shapes and fixtures to do physics)
    with open("WDB_live_map.json") as f:
        map_data = json.load(f)
        
    state = {
        "discs": [None]*14 + [frame["obs"]],
        "physics": {
            "shapes": map_data["physics"]["shapes"],
            "fixtures": map_data["physics"]["fixtures"],
            "bodies": [
                {"p": [frame["ball"]["x"], frame["ball"]["y"]], "lv": [frame["ball"]["vx"], frame["ball"]["vy"]], "a": frame["ball"]["a"], "av": frame["ball"]["av"], "s": {"n": "DeathBall", "d": True}}
            ] + [{"p": [o["x"], o["y"]], "lv": [o["vx"], o["vy"]], "a": 0, "av": 0, "s": {"r": 1.0}} for o in frame["others"]],
            "ss": map_data["physics"].get("ss", [])
        },
        "capZones": frame["capZones"],
        "rl": frame["rl"],
        "ftu": -1
    }
    
    # Fill ego data
    state["discs"][14].update({
        "x": frame["obs"]["x"], "y": frame["obs"]["y"], 
        "xv": frame["obs"]["vx"], "yv": frame["obs"]["vy"], 
        "team": frame.get("team", 2), "a1a": 1000
    })
    
    # 3. Build Python Obs
    builder = ObsBuilder()
    obs = builder.build(state, ego_slot=14)
    assert obs.shape == (122,)
    
    # 4. Extract Rays from obs
    py_dists = []
    for i in range(24):
        angle = i * (2 * math.pi / 24)
        dx, dy = math.cos(angle), math.sin(angle)
        ray_start = 41 + i * 3
        # We only compare the "solid" channel for now
        py_dists.append(obs[ray_start] * builder.L)
        
    # 5. Query the Node Oracle
    rays = []
    for i in range(24):
        angle = i * (2 * math.pi / 24)
        rays.append({
            "ox": frame["obs"]["x"], 
            "oy": frame["obs"]["y"], 
            "dx": math.cos(angle), 
            "dy": math.sin(angle)
        })
        
    req = {
        "state": state,
        "rays": rays,
        "maxDist": 500
    }
    
    print("Running Box2D Oracle (node reference/oracle_raycast.mjs)...")
    proc = subprocess.run(
        ["node", "reference/oracle_raycast.mjs"],
        input=json.dumps(req),
        capture_output=True,
        text=True
    )
    
    if proc.returncode != 0:
        print("Node stderr:", proc.stderr)
        raise RuntimeError("Oracle failed")
        
    js_dists = json.loads(proc.stdout)
    
    # 6. Compare
    matches = 0
    for py, js in zip(py_dists, js_dists):
        # 1e-4 tolerance for float differences
        if abs(py - js) < 1e-4:
            matches += 1
            
    agreement = (matches / 24) * 100
    print(f"Raycast Agreement: {matches}/24 ({agreement:.1f}%)")
    
    if agreement >= 99.0:
        print("SUCCESS: C2 Oracle >= 99% agreement!")
    else:
        print("FAILED: C2 Oracle agreement below 99%.")
        for i, (py, js) in enumerate(zip(py_dists, js_dists)):
            if abs(py - js) >= 1e-4:
                print(f"  Ray {i:2d}: Py={py:.2f}, JS={js:.2f}")

if __name__ == "__main__":
    test_c2_oracle()