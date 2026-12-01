import numpy as np
import math

class ObsBuilder:
    def __init__(self, schema_dim=122):
        self.schema_dim = schema_dim
        self.L = 500.0
        self.R_g = 10.0
        self.v_s = math.sqrt(2 * 20 * self.L)
        
    def build(self, state, ego_slot, prev_action_mask=0):
        obs = np.zeros(self.schema_dim, dtype=np.float32)
        if not state or not state.get("discs") or ego_slot < 0 or ego_slot >= len(state["discs"]): 
            return obs
        
        ego = state["discs"][ego_slot]
        if not ego: return obs
            
        physics = state.get("physics", {})
        shapes = physics.get("shapes", [])
        fixtures = physics.get("fixtures", [])
        bodies = physics.get("bodies", [])
        ss = physics.get("ss", [])
        capZones = state.get("capZones", []) or []

        capZoneSet = set()
        for cz in capZones:
            if cz and cz.get("i") is not None: 
                capZoneSet.add(cz["i"])

        fixture_to_body = {}
        for b_idx, b in enumerate(bodies):
            if b and b.get("fx"):
                for fx in b["fx"]: 
                    fixture_to_body[fx] = b_idx

        fixture_transforms = [None] * len(fixtures)
        for i, f in enumerate(fixtures):
            if not f or f.get("np"): continue
            sh = shapes[f["sh"]]
            if not sh: continue
            b_idx = fixture_to_body.get(i)
            b = bodies[b_idx] if b_idx is not None and b_idx < len(bodies) else None
            fixture_transforms[i] = self._get_world_transform(sh, b)

        obs[0], obs[1] = ego["x"] / self.L, ego["y"] / self.L
        obs[2], obs[3] = ego["xv"] / self.v_s, ego["yv"] / self.v_s
        obs[4] = (ego.get("a1a") if ego.get("a1a") is not None else 1000) / 1000.0
        obs[5] = 1.0 if ego.get("heavy", False) else 0.0
        
        sw = ego.get("swing")
        obs[6] = 1.0 if sw else 0.0
        if sw:
            ax, ay = ego["x"], ego["y"]
            if sw.get("p") is not None and sw.get("b") is not None and sw["b"] < len(bodies):
                lx, ly = 0, 0
                if isinstance(sw["p"], (list, tuple)): 
                    lx, ly = sw["p"][0], sw["p"][1]
                elif isinstance(sw["p"], dict) and sw["p"].get("x") is not None: 
                    lx, ly = sw["p"]["x"], sw["p"]["y"]
                b = bodies[sw["b"]]
                ba = b.get("a", 0)
                ax = b["p"][0] + lx * math.cos(ba) - ly * math.sin(ba)
                ay = b["p"][1] + lx * math.sin(ba) + ly * math.cos(ba)
            elif "a" in sw and isinstance(sw["a"], dict) and sw["a"].get("x") is not None:
                ax, ay = sw["a"]["x"], sw["a"]["y"]
            elif "a" in sw and isinstance(sw["a"], (list, tuple)):
                ax, ay = sw["a"][0], sw["a"][1]
            elif "x" in sw:
                ax, ay = sw["x"], sw["y"]
            elif "p" in sw and isinstance(sw["p"], dict) and sw["p"].get("x") is not None:
                ax, ay = sw["p"]["x"], sw["p"]["y"]
            elif "p" in sw and isinstance(sw["p"], (list, tuple)):
                ax, ay = sw["p"][0], sw["p"][1]
                
            dx, dy = ax - ego["x"], ay - ego["y"]
            obs[7], obs[8], obs[9] = dx / self.R_g, dy / self.R_g, math.sqrt(dx*dx + dy*dy) / self.R_g
            
        is_grounded = 0.0
        if abs(ego["yv"]) < 4.0:
            min_d = self.L
            for i, f in enumerate(fixtures):
                if not f or f.get("np") or f.get("d") or i in capZoneSet: continue
                sh = shapes[f["sh"]]
                if not sh or not fixture_transforms[i]: continue
                hit = self._ray_intersect_shape(ego["x"], ego["y"], 0, 1, sh, fixture_transforms[i], ss, f["sh"])
                if 0 <= hit < min_d: min_d = hit
            if min_d < 1.15: is_grounded = 1.0
        obs[10] = is_grounded
        
        for i in range(6):
            obs[11+i] = 1.0 if (prev_action_mask & (1<<i)) else 0.0
            
        entity_feats = []
        ball = None
        for b in bodies:
            if b and b.get("s") and b["s"].get("n") == "DeathBall":
                ball = b; break
        if ball:
            bx, by = ball["p"][0], ball["p"][1]
            bvx, bvy = ball["lv"][0], ball["lv"][1]
            dist = math.sqrt((bx-ego["x"])**2 + (by-ego["y"])**2)
            closing = ((ego["x"]-bx)*(ego["xv"]-bvx) + (ego["y"]-by)*(ego["yv"]-bvy)) / max(dist, 1e-5)
            entity_feats.append([ (bx-ego["x"])/self.L, (by-ego["y"])/self.L, (bvx-ego["xv"])/self.v_s, (bvy-ego["yv"])/self.v_s, dist/self.L, closing/self.v_s, 1.0, 0.0, 0.0, 1.0, 0.0 ])
            
        for i, d in enumerate(state["discs"]):
            if i == ego_slot or not d: continue
            dist = math.sqrt((d["x"]-ego["x"])**2 + (d["y"]-ego["y"])**2)
            closing = ((ego["x"]-d["x"])*(ego["xv"]-d["xv"]) + (ego["y"]-d["y"])*(ego["yv"]-d["yv"])) / max(dist, 1e-5)
            is_ally = 1.0 if d.get("team") == ego.get("team") else 0.0
            a1a = d.get("a1a") if d.get("a1a") is not None else 1000
            entity_feats.append([ (d["x"]-ego["x"])/self.L, (d["y"]-ego["y"])/self.L, (d["xv"]-ego["xv"])/self.v_s, (d["yv"]-ego["yv"])/self.v_s, dist/self.L, closing/self.v_s, 0.0, is_ally, 1.0-is_ally, 1.0, a1a/1000.0 ])
            
        if entity_feats:
            ef = np.array(entity_feats)
            obs[17:28] = ef.mean(axis=0)
            obs[28:39] = ef.max(axis=0)
            
        obs[39], obs[40] = 1.0, 0.0
        
        for i in range(24):
            angle = i * (2 * math.pi / 24)
            dx, dy = math.cos(angle), math.sin(angle)
            dists = self._cast_ray_channels(ego["x"], ego["y"], dx, dy, self.L, shapes, fixtures, fixture_transforms, ss, capZoneSet)
            obs[41+i*3 + 0] = dists[0] / self.L
            obs[41+i*3 + 1] = dists[1] / self.L
            obs[41+i*3 + 2] = dists[2] / self.L
            
        candidates = []
        a1a = ego.get("a1a") if ego.get("a1a") is not None else 1000
        if a1a > 500:
            for i, f in enumerate(fixtures):
                # Addendum 1, 2, 3: Skip np, ng, death, capZones, and the DeathBall's fixture
                if not f or f.get("np") or f.get("ng") or f.get("d") or i in capZoneSet: continue
                
                b_idx = fixture_to_body.get(i)
                b = bodies[b_idx] if b_idx is not None and b_idx < len(bodies) else None
                if b and b.get("s") and b["s"].get("n") == "DeathBall": continue # Skip ball fixture here
                
                sh = shapes[f["sh"]]
                if not sh or not fixture_transforms[i]: continue
                
                if not self._aabb_overlap(ego["x"], ego["y"], sh, fixture_transforms[i], f["sh"], ss): continue
                
                wx, wy, d = self._get_closest_point(ego["x"], ego["y"], sh, fixture_transforms[i], ss, f["sh"])
                if d < 10.0:
                    inside = self._test_point(ego["x"], ego["y"], sh, fixture_transforms[i], ss, f["sh"])
                    if not f.get("ig") and inside: continue
                    candidates.append({ "dx": wx - ego["x"], "dy": wy - ego["y"], "d": d, "is_ball": False })
                        
            if ball:
                bx, by = ball["p"][0], ball["p"][1]
                dist = math.sqrt((bx-ego["x"])**2 + (by-ego["y"])**2) - 1.0417
                if 0 <= dist < 10.0:
                    nrm = math.sqrt((bx-ego["x"])**2 + (by-ego["y"])**2)
                    candidates.append({ "dx": (bx-ego["x"])/nrm * dist, "dy": (by-ego["y"])/nrm * dist, "d": dist, "is_ball": True })
                    
            candidates.sort(key=lambda c: c["d"])
            
        if candidates:
            best = candidates[0]
            obs[113], obs[114], obs[115] = best["dx"] / self.R_g, best["dy"] / self.R_g, best["d"] / self.R_g
            obs[116] = 1.0 if best["is_ball"] else 0.0
            obs[117] = 1.0
        else:
            obs[113], obs[114], obs[115] = 0.0, 0.0, 2.0
            obs[116], obs[117] = 0.0, 0.0
            
        rl = state.get("rl") if state.get("rl") is not None else 0
        ftu = state.get("ftu") if state.get("ftu") is not None else -1
        obs[120] = rl / 2000.0
        obs[121] = 1.0 if ftu > 0 else 0.0
        return obs

    def _get_world_transform(self, sh, b):
        bx, by, ba = (b["p"][0], b["p"][1], b.get("a", 0)) if b else (0, 0, 0)
        lcx = sh.get("c")[0] if sh.get("c") else 0
        lcy = sh.get("c")[1] if sh.get("c") else 0
        cos_b, sin_b = math.cos(ba), math.sin(ba)
        return (lcx * cos_b - lcy * sin_b + bx, lcx * sin_b + lcy * cos_b + by, sh.get("a", 0) + ba)

    def _aabb_overlap(self, px, py, sh, tr, sh_idx, ss):
        w = min(sh.get("w",0), 10000)/2
        h = min(sh.get("h",0), 10000)/2
        r = min(sh.get("r",0), 10000)
        if sh.get("sk") == 1:
            for pair in ss:
                if pair[0] == sh_idx: w*=pair[1]; h*=pair[1]; r*=pair[1]
        
        ex, ey = r, r
        if sh.get("type") == "bx":
            cos_a, sin_a = math.cos(tr[2]), math.sin(tr[2])
            ex = abs(w * cos_a) + abs(h * sin_a)
            ey = abs(w * sin_a) + abs(h * cos_a)
            
        return abs(px - tr[0]) <= ex + 10 and abs(py - tr[1]) <= ey + 10

    def _test_point(self, px, py, sh, tr, ss, sh_idx):
        w = min(sh.get("w",0), 10000)/2
        h = min(sh.get("h",0), 10000)/2
        r = min(sh.get("r",0), 10000)
        if sh.get("sk") == 1:
            for pair in ss:
                if pair[0] == sh_idx: w*=pair[1]; h*=pair[1]; r*=pair[1]
        
        cos_a, sin_a = math.cos(-tr[2]), math.sin(-tr[2])
        lpx = (px - tr[0]) * cos_a - (py - tr[1]) * sin_a
        lpy = (px - tr[0]) * sin_a + (py - tr[1]) * cos_a
        if sh["type"] == "ci": return lpx**2 + lpy**2 <= r*r
        elif sh["type"] == "bx": return abs(lpx) <= w and abs(lpy) <= h
        return False

    def _get_closest_point(self, px, py, sh, tr, ss, sh_idx):
        w = min(sh.get("w",0), 10000)/2
        h = min(sh.get("h",0), 10000)/2
        r = min(sh.get("r",0), 10000)
        if sh.get("sk") == 1:
            for pair in ss:
                if pair[0] == sh_idx: w*=pair[1]; h*=pair[1]; r*=pair[1]
        
        if sh["type"] == "ci":
            dx, dy = px - tr[0], py - tr[1]
            L_dist = math.sqrt(dx*dx + dy*dy)
            d = max(0, L_dist - r)
            if L_dist == 0: return (tr[0] + r, tr[1], d)
            nx, ny = dx / L_dist, dy / L_dist
            return (px - nx * d, py - ny * d, d)
        elif sh["type"] == "bx":
            cos_a, sin_a = math.cos(-tr[2]), math.sin(-tr[2])
            lpx = (px - tr[0]) * cos_a - (py - tr[1]) * sin_a
            lpy = (px - tr[0]) * sin_a + (py - tr[1]) * cos_a
            clx = max(-w, min(w, lpx))
            cly = max(-h, min(h, lpy))
            cos_a2, sin_a2 = math.cos(tr[2]), math.sin(tr[2])
            wx = clx * cos_a2 - cly * sin_a2 + tr[0]
            wy = clx * sin_a2 + cly * cos_a2 + tr[1]
            return (wx, wy, math.sqrt((px-wx)**2 + (py-wy)**2))
        return (px, py, float('inf'))

    def _cast_ray_channels(self, ox, oy, dx, dy, max_dist, shapes, fixtures, transforms, ss, capZoneSet):
        solid, death, goal = max_dist, max_dist, max_dist
        for i, f in enumerate(fixtures):
            if not f or f.get("np"): continue
            sh = shapes[f["sh"]]
            if not sh or not transforms[i]: continue
            hit = self._ray_intersect_shape(ox, oy, dx, dy, sh, transforms[i], ss, f["sh"])
            if hit >= 0 and hit < max_dist:
                if f.get("d"): death = min(death, hit)
                elif i in capZoneSet: goal = min(goal, hit)
                else: solid = min(solid, hit)
        return [solid, death, goal]

    def _ray_intersect_shape(self, ox, oy, dx, dy, sh, tr, ss, shape_idx):
        w = min(sh.get("w", 0), 10000)/2
        h = min(sh.get("h", 0), 10000)/2
        r = min(sh.get("r", 0), 10000)
        if sh.get("sk") == 1:
            for pair in ss:
                if pair[0] == shape_idx: w*=pair[1]; h*=pair[1]; r*=pair[1]
        
        cos_a, sin_a = math.cos(-tr[2]), math.sin(-tr[2])
        lox = (ox - tr[0]) * cos_a - (oy - tr[1]) * sin_a
        loy = (ox - tr[0]) * sin_a + (oy - tr[1]) * cos_a
        ldx = dx * cos_a - dy * sin_a
        ldy = dx * sin_a + dy * cos_a
        
        if sh["type"] == "ci":
            b_val, c = lox*ldx + loy*ldy, lox*lox + loy*loy - r*r
            disc = b_val*b_val - c
            if disc >= 0:
                t1 = -b_val - math.sqrt(disc)
                if t1 >= 0: return t1
                t2 = -b_val + math.sqrt(disc)
                if t2 >= 0: return t2
            return -1
        elif sh["type"] == "bx":
            tmin, tmax = -float('inf'), float('inf')
            if abs(ldx) < 1e-8:
                if lox < -w or lox > w: return -1
            else:
                t1, t2 = (-w - lox) / ldx, ( w - lox) / ldx
                tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if abs(ldy) < 1e-8:
                if loy < -h or loy > h: return -1
            else:
                t1, t2 = (-h - loy) / ldy, ( h - loy) / ldy
                tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if tmax >= tmin and tmax >= 0: return tmin if tmin >= 0 else tmax
            return -1
        return -1