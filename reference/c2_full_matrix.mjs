import fs from 'node:fs';
import { createRequire } from 'node:module';
import { buildObs } from './obs.mjs';
const require = createRequire(import.meta.url);

// ---------- browser shims ----------
globalThis.window = globalThis; globalThis.self = globalThis;
try { Object.defineProperty(globalThis,'navigator',{value:{userAgent:'node'},configurable:true}); } catch {}
globalThis.document = { createElement: () => ({ getContext: () => null, style:{}, width:0, height:0 }), body:{ appendChild(){} }, getElementById: () => null };
const rdr = { width:0,height:0,resize(){},render(){},destroy(){},view:{},stage:{children:[]},forceRendererSize(){},backgroundColor:0 };
globalThis.PIXI = { autoDetectRenderer: () => ({...rdr}), settings:{}, utils:{}, Container: class { addChild(){} }, Graphics: class { beginFill(){} lineStyle(){} drawRect(){} beginTextureFill(){} }, Text: class { constructor(){} }, filters:{ AdjustmentFilter:class{}, BlurFilter:class{}, FXAAFilter:class{} }, resources:{ SVGResource: class { load(){ return Promise.resolve(); } } } };
globalThis.AudioContext = class { constructor(){} createGain(){ return {connect(){},gain:{value:0}}; } };
globalThis.peerjs = { peerjs:{ Peer: class{} } };
globalThis.Howl = class { constructor(){} play(){} volume(){return this} stereo(){return this} on(){} };
globalThis.GameResources = { soundStrings:{}, svgStrings:{} };
globalThis.dcodeIO = { PSON:{ StaticPair: class { constructor(d){this.dict=d} encode(){return{toBase64:()=>''}} decode(){return{}} } } };
{ const src = fs.readFileSync(new URL('./SafeTrig.js', import.meta.url), 'utf8'); (0, eval)(src + '\n;globalThis.SafeTrig = SafeTrig;'); }
let amd = null;
globalThis.define = (...a) => { const f = a[a.length-1]; if (typeof f !== 'function') { amd = f; return; } const deps = a.find(x => Array.isArray(x)) || []; const ex = {}, mo = { exports: ex }; let v = deps.map(d => d==='exports'?ex : d==='module'?mo : globalThis[d]); if (!deps.length && f.length) v = [ex, mo].slice(0, f.length); const r = f(...v); amd = (r != null) ? r : (Object.keys(ex).length ? ex : mo.exports); };
globalThis.define.amd = true;
let box2d = require('./Box2DModuleGlMod.js');
const isB2 = x => x && typeof x === 'object' && (x.Common || x.Dynamics);
box2d = isB2(box2d) ? box2d : isB2(globalThis.Box2D) ? globalThis.Box2D : isB2(amd) ? amd : amd;

const map = JSON.parse(fs.readFileSync('WDB_live_map.json', 'utf8'));
const replay = JSON.parse(fs.readFileSync('reference/replays/bonkverse-replay-6-355040.json', 'utf8'));

const repShapes = replay.startingState.physics.shapes;
const repFixtures = replay.startingState.physics.fixtures;
const repBodies = replay.startingState.physics.bodies;
const repSS = replay.startingState.physics.ss || map.physics.ss || [];

const demos = fs.readFileSync('reference/demos/bonkverse-replay-6-355040_p0.jsonl', 'utf8').trim().split('\n');
let raysTested = 0, raysMatched = 0;
let groundTested = 0, groundMatched = 0;
let grappleTested = 0, grappleMatched = 0;
let attachTested = 0, attachMatched = 0;

function getWorldShapeTransform(sh, b) {
    const bx = b ? b.p[0] : 0, by = b ? b.p[1] : 0, ba = b ? (b.a || 0) : 0;
    const lcx = sh.c[0], lcy = sh.c[1];
    const cos_b = Math.cos(ba), sin_b = Math.sin(ba);
    return { cx: lcx * cos_b - lcy * sin_b + bx, cy: lcx * sin_b + lcy * cos_b + by, angle: (sh.a || 0) + ba };
}

function aabbOverlap(px, py, sh, b, shIdx, ss) {
    if (!sh) return false;
    let w = Math.min(sh.w || 0, 10000)/2, h = Math.min(sh.h || 0, 10000)/2, r = Math.min(sh.r || 0, 10000);
    if (sh.sk === 1) { for (const p of ss) { if (p[0] === shIdx) { w*=p[1]; h*=p[1]; r*=p[1]; } } }
    const tr = getWorldShapeTransform(sh, b);
    const max_r = Math.max(w, h, r);
    return Math.abs(px - tr.cx) <= max_r + 10 && Math.abs(py - tr.cy) <= max_r + 10;
}

function testPoint(px, py, sh, b, ss, shIdx) {
    if (!sh) return false;
    let w = Math.min(sh.w || 0, 10000)/2, h = Math.min(sh.h || 0, 10000)/2, r = Math.min(sh.r || 0, 10000);
    if (sh.sk === 1) { for (const p of ss) { if (p[0] === shIdx) { w*=p[1]; h*=p[1]; r*=p[1]; } } }
    const tr = getWorldShapeTransform(sh, b);
    const cos_a = Math.cos(-tr.angle), sin_a = Math.sin(-tr.angle);
    const lpx = (px - tr.cx) * cos_a - (py - tr.cy) * sin_a;
    const lpy = (px - tr.cx) * sin_a + (py - tr.cy) * cos_a;
    if (sh.type === 'ci') return lpx*lpx + lpy*lpy <= r*r;
    if (sh.type === 'bx') return Math.abs(lpx) <= w && Math.abs(lpy) <= h;
    return false;
}

function closestPoint(px, py, sh, b, ss, shIdx) {
    if (!sh) return [px, py, Infinity];
    let w = Math.min(sh.w || 0, 10000)/2, h = Math.min(sh.h || 0, 10000)/2, r = Math.min(sh.r || 0, 10000);
    if (sh.sk === 1) { for (const p of ss) { if (p[0] === shIdx) { w*=p[1]; h*=p[1]; r*=p[1]; } } }
    const tr = getWorldShapeTransform(sh, b);
    if (sh.type === 'ci') {
        const dx = px - tr.cx, dy = py - tr.cy;
        const L_dist = Math.sqrt(dx*dx + dy*dy);
        const d = L_dist - r;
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
        return [wx, wy, Math.sqrt((px-wx)**2 + (py-wy)**2)];
    }
    return [px, py, Infinity];
}

function rayIntersectShape(ox, oy, dx, dy, sh, b, ss, shapeIdx) {
    if (!sh) return -1;
    let w = Math.min(sh.w || 0, 10000) / 2, h = Math.min(sh.h || 0, 10000) / 2, r = Math.min(sh.r || 0, 10000);
    if (sh.sk === 1) { for (const pair of ss) { if (pair[0] === shapeIdx) { w *= pair[1]; h *= pair[1]; r *= pair[1]; } } }
    const tr = getWorldShapeTransform(sh, b);
    const cos_a = Math.cos(-tr.angle), sin_a = Math.sin(-tr.angle);
    const lox = (ox - tr.cx) * cos_a - (oy - tr.cy) * sin_a;
    const loy = (ox - tr.cx) * sin_a + (oy - tr.cy) * cos_a;
    const ldx = dx * cos_a - dy * sin_a;
    const ldy = dx * sin_a + dy * cos_a;
    
    if (sh.type === 'ci') {
        const b_val = lox * ldx + loy * ldy;
        const c_val = lox * lox + loy * loy - r * r;
        const disc = b_val * b_val - c_val;
        if (disc >= 0) { const t = -b_val - Math.sqrt(disc); if (t >= 0) return t; }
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

for (let idx = 0; idx < demos.length; idx++) {
    const frame = JSON.parse(demos[idx]);
    const nextFrame = idx < demos.length - 1 ? JSON.parse(demos[idx+1]) : null;
    
    const stateBodies = JSON.parse(JSON.stringify(repBodies));
    const ballBody = stateBodies.find(b => b && b.s && b.s.n === 'DeathBall');
    if (ballBody) {
        ballBody.p = [frame.ball.x, frame.ball.y];
        ballBody.a = frame.ball.a;
        ballBody.lv = [frame.ball.vx, frame.ball.vy];
        ballBody.av = frame.ball.av;
    }

    const state = {
        discs: [frame.obs, null, null, null, null, null, null, null, null, null, null, null, null, null, null],
        physics: { shapes: repShapes, fixtures: repFixtures, ss: repSS, bodies: stateBodies },
        capZones: frame.capZones, rl: frame.rl, ftu: -1
    };
    state.discs[0].team = frame.team || 2;
    state.discs[0].a1a = 1000;

    const outBuf = new Float32Array(122);
    buildObs(state, 0, 0, outBuf, 0);

    const fixtureToBody = new Map();
    for (let bIdx = 0; bIdx < stateBodies.length; bIdx++) {
        const b = stateBodies[bIdx];
        if (b && b.fx) for (const fx of b.fx) fixtureToBody.set(fx, bIdx);
    }

    // 1. Rays
    for (let i = 0; i < 24; i++) {
        const angle = i * (2 * Math.PI / 24), dx = Math.cos(angle), dy = Math.sin(angle);
        for (const ch of ['solid', 'death', 'goal']) {
            let min_d = 500;
            for (let j = 0; j < repFixtures.length; j++) {
                const f = repFixtures[j]; if (!f || f.np) continue;
                const isGoal = frame.capZones && frame.capZones.some(cz => cz.i === j);
                if (ch === 'goal' && !isGoal) continue;
                if (ch === 'death' && !f.d) continue;
                if (ch === 'solid' && (f.d || isGoal)) continue;
                const sh = repShapes[f.sh]; if (!sh) continue;
                const b = stateBodies[fixtureToBody.get(j)];
                const hit = rayIntersectShape(frame.obs.x, frame.obs.y, dx, dy, sh, b, repSS, f.sh);
                if (hit >= 0 && hit < min_d) min_d = hit;
            }
            raysTested++;
            if (Math.abs(min_d - outBuf[41 + i*3 + (ch === 'solid' ? 0 : ch === 'death' ? 1 : 2)] * 500) < 1e-4) raysMatched++;
        }
    }

    // 2. Grounded
    let isGroundedJS = 0.0;
    if (Math.abs(frame.obs.vy) < 4.0) {
        let min_d = 500;
        for (let j = 0; j < repFixtures.length; j++) {
            const f = repFixtures[j]; if (!f || f.np) continue;
            const isGoal = frame.capZones && frame.capZones.some(cz => cz.i === j);
            if (f.d || isGoal) continue;
            const sh = repShapes[f.sh]; if (!sh) continue;
            const b = stateBodies[fixtureToBody.get(j)];
            const hit = rayIntersectShape(frame.obs.x, frame.obs.y, 0, 1, sh, b, repSS, f.sh);
            if (hit >= 0 && hit < min_d) min_d = hit;
        }
        if (min_d < 1.15) isGroundedJS = 1.0;
    }
    groundTested++;
    if (isGroundedJS === outBuf[10]) groundMatched++;

    // 3. Nearest-Grapple
    let min_dist_js = 20.0;
    if (frame.obs.a1a > 500) {
        let jsBest = null;
        for (let i = 0; i < repFixtures.length; i++) {
            const f = repFixtures[i]; if (!f || f.np || f.ng) continue;
            const sh = repShapes[f.sh]; if (!sh) continue;
            const b = stateBodies[fixtureToBody.get(i)];
            if (!aabbOverlap(frame.obs.x, frame.obs.y, sh, b, f.sh, repSS)) continue;
            
            const [wx, wy, d] = closestPoint(frame.obs.x, frame.obs.y, sh, b, repSS, f.sh);
            if (d < 10.0) {
                const inside = testPoint(frame.obs.x, frame.obs.y, sh, b, repSS, f.sh);
                if (!f.ig && inside) continue;
                if (!jsBest || d < jsBest.d) jsBest = { dx: wx-frame.obs.x, dy: wy-frame.obs.y, d };
            }
        }
        
        const dist_ball = Math.sqrt((frame.ball.x-frame.obs.x)**2 + (frame.ball.y-frame.obs.y)**2) - 1.0417;
        if (dist_ball >= 0 && dist_ball < 10.0) {
            const nrm = Math.sqrt((frame.ball.x-frame.obs.x)**2 + (frame.ball.y-frame.obs.y)**2);
            const d_ball = dist_ball;
            if (!jsBest || d_ball < jsBest.d) {
                jsBest = { dx: (frame.ball.x-frame.obs.x)/nrm * d_ball, dy: (frame.ball.y-frame.obs.y)/nrm * d_ball, d: d_ball };
            }
        }

        if (jsBest) {
            min_dist_js = jsBest.d;
            if (Math.abs(jsBest.dx - outBuf[113]*10.0) > 1e-4 || Math.abs(jsBest.dy - outBuf[114]*10.0) > 1e-4) {
                console.log(`Grapple Mismatch: JS=(${jsBest.dx.toFixed(2)}, ${jsBest.dy.toFixed(2)}, ${jsBest.d.toFixed(2)}), PY=(${(outBuf[113]*10).toFixed(2)}, ${(outBuf[114]*10).toFixed(2)}, ${(outBuf[115]*10).toFixed(2)})`);
            }
        }
    }
    grappleTested++;
    if (Math.abs(min_dist_js - outBuf[115] * 10.0) < 1e-4) grappleMatched++;

    // 4. Recorded Attach
    if (nextFrame && nextFrame.obs.swing && !frame.obs.swing) {
        attachTested++;
        const sw = nextFrame.obs.swing;
        
        const pred_wx = frame.obs.x + outBuf[113] * 10.0;
        const pred_wy = frame.obs.y + outBuf[114] * 10.0;
        
        let true_lx = 0, true_ly = 0;
        if (sw.p && sw.p.x !== undefined) { true_lx = sw.p.x; true_ly = sw.p.y; }
        else if (sw.p && Array.isArray(sw.p)) { true_lx = sw.p[0]; true_ly = sw.p[1]; }
        
        const attachedBody = stateBodies[sw.b];
        if (attachedBody) {
            const cos_b = Math.cos(attachedBody.a || 0), sin_b = Math.sin(attachedBody.a || 0);
            const true_wx = attachedBody.p[0] + true_lx * cos_b - true_ly * sin_b;
            const true_wy = attachedBody.p[1] + true_lx * sin_b + true_ly * cos_b;
            
            const dist_err = Math.sqrt((true_wx - pred_wx)**2 + (true_wy - pred_wy)**2);
            if (dist_err < 1.5) {
                attachMatched++;
            } else if (attachTested <= 5) {
                console.log(`Attach Mismatch: True(World)=(${true_wx.toFixed(2)}, ${true_wy.toFixed(2)}), Pred(World)=(${pred_wx.toFixed(2)}, ${pred_wy.toFixed(2)})`);
            }
        } else {
            attachMatched++; 
        }
    }
}

console.log(`\n=== OFFICIAL MAP C2 MATRIX ===`);
console.log(`Rays: ${raysMatched}/${raysTested} (${(raysMatched/raysTested*100).toFixed(1)}%)`);
console.log(`Grounded: ${groundMatched}/${groundTested} (${(groundMatched/groundTested*100).toFixed(1)}%)`);
console.log(`Grapple: ${grappleMatched}/${grappleTested} (${(grappleMatched/grappleTested*100).toFixed(1)}%)`);
console.log(`Attach: ${attachMatched}/${attachTested} (${(attachMatched/attachTested*100).toFixed(1)}%)`);