export const OBS_DIM = 122;
const L = 500.0, R_g = 10.0, v_s = Math.sqrt(2 * 20 * L);

function getWorldShapeTransform(sh, b) {
    const bx = (b && b.p) ? b.p[0] : 0;
    const by = (b && b.p) ? b.p[1] : 0;
    const ba = (b && b.a !== undefined) ? b.a : 0;
    const lcx = sh && sh.c ? sh.c[0] : 0;
    const lcy = sh && sh.c ? sh.c[1] : 0;
    const cos_b = Math.cos(ba), sin_b = Math.sin(ba);
    return {
        cx: lcx * cos_b - lcy * sin_b + bx,
        cy: lcx * sin_b + lcy * cos_b + by,
        angle: (sh && sh.a !== undefined ? sh.a : 0) + ba
    };
}

function rayIntersectShape(ox, oy, dx, dy, sh, tr, ss, shapeIdx) {
    if (!sh) return -1;
    let w = Math.min(sh.w || 0, 10000) / 2;
    let h = Math.min(sh.h || 0, 10000) / 2;
    let r = Math.min(sh.r || 0, 10000);
    
    if (sh.sk === 1) { 
        for (const pair of ss) { 
            if (pair[0] === shapeIdx) { w *= pair[1]; h *= pair[1]; r *= pair[1]; } 
        } 
    }
    
    const cos_a = Math.cos(-tr.angle), sin_a = Math.sin(-tr.angle);
    const lox = (ox - tr.cx) * cos_a - (oy - tr.cy) * sin_a;
    const loy = (ox - tr.cx) * sin_a + (oy - tr.cy) * cos_a;
    const ldx = dx * cos_a - dy * sin_a;
    const ldy = dx * sin_a + dy * cos_a;
    
    if (sh.type === 'ci') {
        const b_val = lox * ldx + loy * ldy;
        const c_val = lox * lox + loy * loy - r * r;
        const disc = b_val * b_val - c_val;
        if (disc >= 0) { 
            const t1 = -b_val - Math.sqrt(disc); 
            if (t1 >= 0) return t1; 
            const t2 = -b_val + Math.sqrt(disc);
            if (t2 >= 0) return t2; 
        }
        return -1;
    } else if (sh.type === 'bx') {
        let tmin = -Infinity, tmax = Infinity;
        if (Math.abs(ldx) < 1e-8) { if (lox < -w || lox > w) return -1; }
        else { const t1 = (-w - lox) / ldx, t2 = (w - lox) / ldx; tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2)); }
        if (Math.abs(ldy) < 1e-8) { if (loy < -h || loy > h) return -1; }
        else { const t1 = (-h - loy) / ldy, t2 = (h - loy) / ldy; tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2)); }
        if (tmax >= tmin && tmax >= 0) return tmin >= 0 ? tmin : tmax;
        return -1;
    }
    return -1;
}

function aabbOverlap(px, py, sh, tr, shIdx, ss) {
    if (!sh) return false;
    let w = Math.min(sh.w || 0, 10000) / 2;
    let h = Math.min(sh.h || 0, 10000) / 2;
    let r = Math.min(sh.r || 0, 10000);
    
    if (sh.sk === 1) { 
        for (const p of ss) { 
            if (p[0] === shIdx) { w *= p[1]; h *= p[1]; r *= p[1]; } 
        } 
    }
    
    let ex = r, ey = r;
    if (sh.type === 'bx') {
        const cos_a = Math.cos(tr.angle), sin_a = Math.sin(tr.angle);
        ex = Math.abs(w * cos_a) + Math.abs(h * sin_a);
        ey = Math.abs(w * sin_a) + Math.abs(h * cos_a);
    }
    
    return Math.abs(px - tr.cx) <= ex + 10 && Math.abs(py - tr.cy) <= ey + 10;
}

function testPoint(px, py, sh, tr, ss, shIdx) {
    if (!sh) return false;
    let w = Math.min(sh.w || 0, 10000) / 2;
    let h = Math.min(sh.h || 0, 10000) / 2;
    let r = Math.min(sh.r || 0, 10000);
    
    if (sh.sk === 1) { 
        for (const p of ss) { 
            if (p[0] === shIdx) { w *= p[1]; h *= p[1]; r *= p[1]; } 
        } 
    }
    
    const cos_a = Math.cos(-tr.angle), sin_a = Math.sin(-tr.angle);
    const lpx = (px - tr.cx) * cos_a - (py - tr.cy) * sin_a;
    const lpy = (px - tr.cx) * sin_a + (py - tr.cy) * cos_a;
    
    if (sh.type === 'ci') return lpx * lpx + lpy * lpy <= r * r;
    if (sh.type === 'bx') return Math.abs(lpx) <= w && Math.abs(lpy) <= h;
    return false;
}

function getClosestPointOnShape(px, py, sh, tr, ss, shIdx) {
    if (!sh) return [px, py, Infinity];
    let w = Math.min(sh.w || 0, 10000) / 2;
    let h = Math.min(sh.h || 0, 10000) / 2;
    let r = Math.min(sh.r || 0, 10000);
    
    if (sh.sk === 1) { 
        for (const p of ss) { 
            if (p[0] === shIdx) { w *= p[1]; h *= p[1]; r *= p[1]; } 
        } 
    }
    
    if (sh.type === 'ci') {
        const dx = px - tr.cx, dy = py - tr.cy;
        const L_dist = Math.sqrt(dx * dx + dy * dy);
        const d = Math.max(0, L_dist - r);
        if (L_dist === 0) return [tr.cx + r, tr.cy, d];
        const nx = dx / L_dist, ny = dy / L_dist;
        return [px - nx * d, py - ny * d, d];
    } else if (sh.type === 'bx') {
        const cos_a = Math.cos(-tr.angle), sin_a = Math.sin(-tr.angle);
        const lpx = (px - tr.cx) * cos_a - (py - tr.cy) * sin_a;
        const lpy = (px - tr.cx) * sin_a + (py - tr.cy) * cos_a;
        const clx = Math.max(-w, Math.min(w, lpx)), cly = Math.max(-h, Math.min(h, lpy));
        const cos_a2 = Math.cos(tr.angle), sin_a2 = Math.sin(tr.angle);
        const wx = clx * cos_a2 - cly * sin_a2 + tr.cx;
        const wy = clx * sin_a2 + cly * cos_a2 + tr.cy;
        return [wx, wy, Math.sqrt((px - wx) ** 2 + (py - wy) ** 2)];
    }
    return [px, py, Infinity];
}

export function buildObs(state, egoSlot, prevActionMask, outBuf, baseOffset) {
    for (let i = 0; i < OBS_DIM; i++) outBuf[baseOffset + i] = 0;
    if (!state || !state.discs || egoSlot < 0 || egoSlot >= state.discs.length) return;
    const ego = state.discs[egoSlot]; if (!ego) return;
    
    const physics = state.physics || {};
    const shapes = physics.shapes || [];
    const fixtures = physics.fixtures || [];
    const bodies = physics.bodies || [];
    const ss = physics.ss || [];
    const capZones = state.capZones || [];

    const capZoneSet = new Set();
    for (const cz of capZones) { if (cz && cz.i !== undefined) capZoneSet.add(cz.i); }

    const fixtureToBody = new Map();
    for (let bIdx = 0; bIdx < bodies.length; bIdx++) {
        const b = bodies[bIdx];
        if (b && b.fx) for (const fx of b.fx) fixtureToBody.set(fx, bIdx);
    }

    const fixtureTransforms = new Array(fixtures.length);
    for (let i = 0; i < fixtures.length; i++) {
        const f = fixtures[i];
        if (!f || f.np) continue;
        const sh = shapes[f.sh];
        if (!sh) continue;
        const b = bodies[fixtureToBody.get(i)];
        fixtureTransforms[i] = getWorldShapeTransform(sh, b);
    }

    outBuf[baseOffset + 0] = ego.x / L; outBuf[baseOffset + 1] = ego.y / L;
    outBuf[baseOffset + 2] = ego.xv / v_s; outBuf[baseOffset + 3] = ego.yv / v_s;
    outBuf[baseOffset + 4] = (ego.a1a ?? 1000) / 1000.0;
    outBuf[baseOffset + 5] = ego.heavy ? 1.0 : 0.0;
    
    const sw = ego.swing;
    outBuf[baseOffset + 6] = sw ? 1.0 : 0.0;
    if (sw) {
        let ax = ego.x, ay = ego.y;
        if (sw.p !== undefined && sw.b !== undefined && bodies[sw.b]) {
            let lx = 0, ly = 0;
            if (Array.isArray(sw.p)) { lx = sw.p[0]; ly = sw.p[1]; }
            else if (sw.p.x !== undefined) { lx = sw.p.x; ly = sw.p.y; }
            const b = bodies[sw.b];
            const ba = b.a || 0;
            ax = b.p[0] + lx * Math.cos(ba) - ly * Math.sin(ba);
            ay = b.p[1] + lx * Math.sin(ba) + ly * Math.cos(ba);
        } else if (sw.a && typeof sw.a === 'object') {
            if (sw.a.x !== undefined) { ax = sw.a.x; ay = sw.a.y; }
            else if (Array.isArray(sw.a)) { ax = sw.a[0]; ay = sw.a[1]; }
        } else if (sw.x !== undefined) { 
            ax = sw.x; ay = sw.y; 
        } else if (sw.p && typeof sw.p === 'object') {
            if (sw.p.x !== undefined) { ax = sw.p.x; ay = sw.p.y; }
            else if (Array.isArray(sw.p)) { ax = sw.p[0]; ay = sw.p[1]; }
        }
        const dx = ax - ego.x, dy = ay - ego.y;
        outBuf[baseOffset + 7] = dx / R_g; outBuf[baseOffset + 8] = dy / R_g; outBuf[baseOffset + 9] = Math.sqrt(dx * dx + dy * dy) / R_g;
    }

    let isGrounded = 0.0;
    if (Math.abs(ego.yv) < 4.0) {
        let min_d = L;
        for (let i = 0; i < fixtures.length; i++) {
            const f = fixtures[i]; if (!f || f.np || f.d || capZoneSet.has(i)) continue;
            const hit = rayIntersectShape(ego.x, ego.y, 0, 1, shapes[f.sh], fixtureTransforms[i], ss, f.sh);
            if (hit >= 0 && hit < min_d) min_d = hit;
        }
        if (min_d < 1.15) isGrounded = 1.0;
    }
    outBuf[baseOffset + 10] = isGrounded;
    for (let i = 0; i < 6; i++) outBuf[baseOffset + 11 + i] = (prevActionMask & (1 << i)) ? 1.0 : 0.0;

    let ball = null;
    for (const b of bodies) { if (b && b.s && b.s.n === 'DeathBall') { ball = b; break; } }

    const feats = [];
    if (ball) {
        const bx = ball.p[0], by = ball.p[1], bvx = ball.lv[0], bvy = ball.lv[1];
        const dist = Math.sqrt((bx - ego.x) ** 2 + (by - ego.y) ** 2);
        const closing = ((ego.x - bx) * (ego.xv - bvx) + (ego.y - by) * (ego.yv - bvy)) / Math.max(dist, 1e-5);
        feats.push([ (bx - ego.x) / L, (by - ego.y) / L, (bvx - ego.xv) / v_s, (bvy - ego.yv) / v_s, dist / L, closing / v_s, 1.0, 0.0, 0.0, 1.0, 0.0 ]);
    }
    for (let i = 0; i < state.discs.length; i++) {
        const d = state.discs[i]; if (i === egoSlot || !d) continue;
        const dist = Math.sqrt((d.x - ego.x) ** 2 + (d.y - ego.y) ** 2);
        const closing = ((ego.x - d.x) * (ego.xv - d.xv) + (ego.y - d.y) * (ego.yv - d.yv)) / Math.max(dist, 1e-5);
        const isAlly = d.team === ego.team ? 1.0 : 0.0;
        feats.push([ (d.x - ego.x) / L, (d.y - ego.y) / L, (d.xv - ego.xv) / v_s, (d.yv - ego.yv) / v_s, dist / L, closing / v_s, 0.0, isAlly, 1.0 - isAlly, 1.0, (d.a1a ?? 1000) / 1000.0 ]);
    }
    if (feats.length > 0) {
        for (let f = 0; f < 11; f++) {
            let sum = 0, max = -Infinity;
            for (const row of feats) { sum += row[f]; if (row[f] > max) max = row[f]; }
            outBuf[baseOffset + 17 + f] = sum / feats.length; outBuf[baseOffset + 28 + f] = max;
        }
    }

    outBuf[baseOffset + 39] = 1.0; outBuf[baseOffset + 40] = 0.0;

    for (let i = 0; i < 24; i++) {
        const angle = i * (2 * Math.PI / 24), dx = Math.cos(angle), dy = Math.sin(angle);
        let solid = L, death = L, goal = L;
        for (let j = 0; j < fixtures.length; j++) {
            const f = fixtures[j]; if (!f || f.np) continue;
            const hit = rayIntersectShape(ego.x, ego.y, dx, dy, shapes[f.sh], fixtureTransforms[j], ss, f.sh);
            if (hit >= 0 && hit < L) {
                if (f.d) { if (hit < death) death = hit; }
                else if (capZoneSet.has(j)) { if (hit < goal) goal = hit; }
                else { if (hit < solid) solid = hit; }
            }
        }
        outBuf[baseOffset + 41 + i * 3 + 0] = solid / L; outBuf[baseOffset + 41 + i * 3 + 1] = death / L; outBuf[baseOffset + 41 + i * 3 + 2] = goal / L;
    }

    // Grapple
    let candidates = [];
    if ((ego.a1a ?? 1000) > 500) {
        for (let i = 0; i < fixtures.length; i++) {
            const f = fixtures[i]; 
            // Addendum 1, 2, 3: Skip np, ng, death, capZones, and the DeathBall's fixture
            if (!f || f.np || f.ng || f.d || capZoneSet.has(i)) continue;
            
            const b = bodies[fixtureToBody.get(i)];
            if (b && b.s && b.s.n === 'DeathBall') continue; // Skip ball fixture here, handled below

            const sh = shapes[f.sh]; if (!sh) continue;
            const tr = fixtureTransforms[i];
            
            if (!aabbOverlap(ego.x, ego.y, sh, tr, f.sh, ss)) continue;
            
            const [wx, wy, d] = getClosestPointOnShape(ego.x, ego.y, sh, tr, ss, f.sh);
            if (d < 10.0) {
                const inside = testPoint(ego.x, ego.y, sh, tr, ss, f.sh);
                if (!f.ig && inside) continue;
                candidates.push({ dx: wx - ego.x, dy: wy - ego.y, d, is_ball: false });
            }
        }
        if (ball) {
            const bx = ball.p[0], by = ball.p[1];
            const dist = Math.sqrt((bx - ego.x) ** 2 + (by - ego.y) ** 2) - 1.0417;
            if (dist < 10.0 && dist >= 0) {
                const nrm = Math.sqrt((bx - ego.x) ** 2 + (by - ego.y) ** 2);
                candidates.push({ dx: (bx - ego.x) / nrm * dist, dy: (by - ego.y) / nrm * dist, d: dist, is_ball: true });
            }
        }
        candidates.sort((a, b) => a.d - b.d);
    }
    
    if (candidates.length > 0) {
        const best = candidates[0];
        outBuf[baseOffset + 113] = best.dx / R_g; outBuf[baseOffset + 114] = best.dy / R_g; outBuf[baseOffset + 115] = best.d / R_g;
        outBuf[baseOffset + 116] = best.is_ball ? 1.0 : 0.0;
        outBuf[baseOffset + 117] = 1.0;
    } else {
        outBuf[baseOffset + 113] = 0; outBuf[baseOffset + 114] = 0; outBuf[baseOffset + 115] = 2.0;
        outBuf[baseOffset + 116] = 0.0;
        outBuf[baseOffset + 117] = 0.0;
    }

    outBuf[baseOffset + 120] = (state.rl ?? 0) / 2000.0; outBuf[baseOffset + 121] = (state.ftu ?? -1) > 0 ? 1.0 : 0.0;
}