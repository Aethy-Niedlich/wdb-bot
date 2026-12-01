#!/usr/bin/env node
// reference/oracle_raycast.mjs
import { createRequire } from 'node:module';
import fs from 'node:fs';
const require = createRequire(import.meta.url);

// ---------- browser shims ----------
globalThis.window = globalThis; globalThis.self = globalThis;
try { Object.defineProperty(globalThis,'navigator',{value:{userAgent:'node'},configurable:true}); } catch {}
globalThis.document = { createElement: () => ({ getContext: () => null, style:{}, width:0, height:0 }),
                        body:{ appendChild(){} }, getElementById: () => null };
globalThis.requestAnimationFrame = cb => setTimeout(() => cb(Date.now()), 16);
globalThis.cancelAnimationFrame = id => clearTimeout(id);
const rdr = { width:0,height:0,resize(){},render(){},destroy(){},view:{},stage:{children:[]},forceRendererSize(){},backgroundColor:0 };
globalThis.PIXI = { autoDetectRenderer: () => ({...rdr}), settings:{}, utils:{},
  Container: class { addChild(){} },
  Graphics: class { beginFill(){} lineStyle(){} drawRect(){} beginTextureFill(){} },
  Text: class { constructor(){ this.resolution=1; this.width=100; this.height=20; this.x=0; this.y=0; this.alpha=1; this.visible=true; } },
  filters:{ AdjustmentFilter:class{}, BlurFilter:class{}, FXAAFilter:class{} },
  resources:{ SVGResource: class { load(){ return Promise.resolve(); } } } };
globalThis.AudioContext = class { constructor(){ this.destination={}; } createGain(){ return {connect(){},gain:{value:0}}; } };
globalThis.peerjs = { peerjs:{ Peer: class{} } };
globalThis.Howl = class { constructor(){} play(){} volume(){return this} stereo(){return this} on(){} };
globalThis.GameResources = { soundStrings:{capIncrease:'',capDecrease:'',discDisc:'',platBounce:''}, svgStrings:{} };
globalThis.dcodeIO = { PSON:{ StaticPair: class { constructor(d){this.dict=d} encode(){return{toBase64:()=>''}} decode(){return{}} } } };

{ const src = fs.readFileSync(new URL('./SafeTrig.js', import.meta.url), 'utf8');
  (0, eval)(src + '\n;globalThis.SafeTrig = SafeTrig;'); }

let amd = null;
globalThis.define = (...a) => { const f = a[a.length-1];
  if (typeof f !== 'function') { amd = f; return; }
  const deps = a.find(x => Array.isArray(x)) || []; const ex = {}, mo = { exports: ex };
  let v = deps.map(d => d==='exports'?ex : d==='module'?mo : globalThis[d]);
  if (!deps.length && f.length) v = [ex, mo].slice(0, f.length);
  const r = f(...v); amd = (r != null) ? r : (Object.keys(ex).length ? ex : mo.exports); };
globalThis.define.amd = true;

let box2d = require('./Box2DModuleGlMod.js');
const isB2 = x => x && typeof x === 'object' && (x.Common || x.Dynamics);
box2d = isB2(box2d) ? box2d : isB2(globalThis.Box2D) ? globalThis.Box2D : isB2(amd) ? amd : amd;

const input = fs.readFileSync(0, 'utf8');
const req = JSON.parse(input);
const state = req.state;
const rays = req.rays;
const maxDist = req.maxDist || 500;

const world = new box2d.Dynamics.b2World(new box2d.Common.Math.b2Vec2(0, 20), true);

const shapes = state.physics.shapes || [];
const fixtures = state.physics.fixtures || [];
const ss = state.physics.ss || [];

for (let i = 0; i < fixtures.length; i++) {
    const fx = fixtures[i];
    if (!fx || fx.np) continue;
    const sh = shapes[fx.sh];
    if (!sh) continue;

    let w = sh.w / 2, h = sh.h / 2, r = sh.r || 0;
    if (sh.sk === 1) {
        for (const pair of ss) {
            if (pair[0] === fx.sh) {
                w *= pair[1]; h *= pair[1]; r *= pair[1];
            }
        }
    }

    const bodyDef = new box2d.Dynamics.b2BodyDef();
    bodyDef.type = box2d.Dynamics.b2Body.b2_staticBody;
    bodyDef.position.Set(sh.c[0], sh.c[1]);
    bodyDef.angle = sh.a || 0;
    const body = world.CreateBody(bodyDef);

    const fixDef = new box2d.Dynamics.b2FixtureDef();
    fixDef.density = 1;
    fixDef.friction = 0.5;
    fixDef.restitution = 0.5;
    
    // Tag fixtures so we can skip non-solid
    if (fx.d) fixDef.userData = 'death';
    else if (state.capZones.some(cz => cz.i === i)) fixDef.userData = 'goal';
    else fixDef.userData = 'solid';

    if (sh.type === 'bx') {
        const poly = new box2d.Collision.Shapes.b2PolygonShape();
        poly.SetAsBox(w, h);
        fixDef.shape = poly;
    } else if (sh.type === 'ci') {
        const circle = new box2d.Collision.Shapes.b2CircleShape(r);
        fixDef.shape = circle;
    }
    body.CreateFixture(fixDef);
}

for (const b of (state.physics.bodies || [])) {
    if (!b) continue;
    const bodyDef = new box2d.Dynamics.b2BodyDef();
    bodyDef.type = box2d.Dynamics.b2Body.b2_dynamicBody;
    bodyDef.position.Set(b.p[0], b.p[1]);
    bodyDef.angle = b.a || 0;
    bodyDef.linearVelocity.Set(b.lv[0], b.lv[1]);
    bodyDef.angularVelocity = b.av || 0;
    const body = world.CreateBody(bodyDef);

    const fixDef = new box2d.Dynamics.b2FixtureDef();
    fixDef.density = 1;
    fixDef.friction = 0.5;
    fixDef.restitution = 0.5;
    
    const radius = b.s?.n === 'DeathBall' ? 1.0417 : 1.0;
    const circle = new box2d.Collision.Shapes.b2CircleShape(radius);
    fixDef.shape = circle;
    body.CreateFixture(fixDef);
}

const results = [];

for (const ray of rays) {
    let hitFraction = 1.0;
    
    // CRITICAL FIX: Return hitFraction instead of 0 to find the CLOSEST hit
    const callback = function(fixture, point, normal, fraction) {
        const body = fixture.GetBody();
        if (body.GetType() === box2d.Dynamics.b2Body.b2_dynamicBody) return -1;
        if (fixture.GetUserData() !== 'solid') return -1;
        
        if (fraction < hitFraction) {
            hitFraction = fraction;
        }
        return hitFraction; 
    };
    
    const p1 = new box2d.Common.Math.b2Vec2(ray.ox, ray.oy);
    const p2 = new box2d.Common.Math.b2Vec2(ray.ox + ray.dx * maxDist, ray.oy + ray.dy * maxDist);
    
    world.RayCast(callback, p1, p2);
    
    results.push(hitFraction * maxDist);
}

console.log(JSON.stringify(results));