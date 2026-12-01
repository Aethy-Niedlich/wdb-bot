import fs from 'node:fs';
import path from 'node:path';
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
const shapes = map.physics.shapes || [];
const fixtures = map.physics.fixtures || [];
const mapBodies = map.physics.bodies || [];
const ss = map.physics.ss || [];
const demos = fs.readFileSync('reference/demos/321746_p14.jsonl', 'utf8').trim().split('\n');
let raysTested = 0, raysMatched = 0, failures = 0;

for (let idx = 0; idx < demos.length; idx++) {
    const frame = JSON.parse(demos[idx]);
    
    const world = new box2d.Dynamics.b2World(new box2d.Common.Math.b2Vec2(0, 20), true);
    const createdFixtures = [];

    for (let bIdx = 0; bIdx < mapBodies.length; bIdx++) {
        const b = mapBodies[bIdx];
        if (!b) continue;
        const bodyDef = new box2d.Dynamics.b2BodyDef(); bodyDef.type = box2d.Dynamics.b2Body.b2_staticBody;
        bodyDef.position.Set(b.p[0], b.p[1]); bodyDef.angle = b.a || 0;
        const body = world.CreateBody(bodyDef);
        
        if (b.fx) {
            for (const fi of b.fx) {
                const fx = fixtures[fi]; if (!fx || fx.np) continue;
                const sh = shapes[fx.sh]; if (!sh) continue;
                
                let w = Math.min(sh.w || 0, 10000) / 2, h = Math.min(sh.h || 0, 10000) / 2, r = Math.min(sh.r || 0, 10000);
                if (sh.sk === 1) { for (const pair of ss) { if (pair[0] === fx.sh) { w *= pair[1]; h *= pair[1]; r *= pair[1]; } } }
                
                const fixDef = new box2d.Dynamics.b2FixtureDef(); fixDef.density = 1;
                fixDef.isSensor = !!fx.d; // FIX: Mark death fixtures as sensors
                fixDef.userData = {}; 
                
                if (sh.type === 'bx') {
                    const poly = new box2d.Collision.Shapes.b2PolygonShape();
                    const center = new box2d.Common.Math.b2Vec2(sh.c[0], sh.c[1]);
                    poly.SetAsOrientedBox(w, h, center, sh.a || 0);
                    fixDef.shape = poly;
                } else if (sh.type === 'ci') {
                    const circle = new box2d.Collision.Shapes.b2CircleShape(r);
                    circle.SetLocalPosition(new box2d.Common.Math.b2Vec2(sh.c[0], sh.c[1]));
                    fixDef.shape = circle;
                }
                
                const fObj = body.CreateFixture(fixDef);
                createdFixtures[fi] = fObj;
            }
        }
    }

    if (frame.capZones) {
        for (const cz of frame.capZones) {
            const fi = createdFixtures[cz.i];
            if (fi) {
                const ud = fi.GetUserData();
                ud.capzone = true;
                ud.capID = cz.i;
                ud.capType = cz.ty;
            }
        }
    }

    const state = {
        discs: [null, null, null, null, null, null, null, null, null, null, null, null, null, null, frame.obs],
        physics: { shapes, fixtures, ss, bodies: mapBodies },
        capZones: frame.capZones, rl: frame.rl, ftu: -1
    };
    state.discs[14].team = frame.team || 2;
    state.discs[14].a1a = 1000;

    const outBuf = new Float32Array(122);
    buildObs(state, 14, 0, outBuf, 0);

    for (let i = 0; i < 24; i++) {
        const angle = i * (2 * Math.PI / 24), dx = Math.cos(angle), dy = Math.sin(angle);
        for (const ch of ['solid', 'death', 'goal']) {
            let hitFraction = 1.0;
            
            const callback = function(fixture, point, normal, fraction) {
                const body = fixture.GetBody();
                if (body.GetType() === box2d.Dynamics.b2Body.b2_dynamicBody) return -1;
                
                const ud = fixture.GetUserData();
                if (ch === 'goal' && (!ud || !ud.capzone)) return -1;
                if (ch === 'death' && !fixture.IsSensor()) return -1;
                if (ch === 'solid' && (ud && ud.capzone || fixture.IsSensor())) return -1;
                
                if (fraction < hitFraction) hitFraction = fraction;
                return hitFraction;
            };
            
            const p1 = new box2d.Common.Math.b2Vec2(frame.obs.x, frame.obs.y);
            const p2 = new box2d.Common.Math.b2Vec2(frame.obs.x + dx * 500, frame.obs.y + dy * 500);
            world.RayCast(callback, p1, p2);
            
            const jsDist = hitFraction * 500;
            const pyDist = outBuf[41 + i*3 + (ch === 'solid' ? 0 : ch === 'death' ? 1 : 2)] * 500;
            
            raysTested++;
            if (Math.abs(jsDist - pyDist) < 1e-4) raysMatched++;
            else if (failures < 10) {
                console.log(`Mismatch: frame ${idx}, ray ${i}, ch ${ch} | JS=${jsDist.toFixed(2)}, PY=${pyDist.toFixed(2)}`);
                failures++;
            }
        }
    }
}

console.log(`\nFull Ray Matrix: ${raysMatched}/${raysTested} (${(raysMatched/raysTested*100).toFixed(1)}%)`);