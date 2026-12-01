import fs from 'node:fs';
const map = JSON.parse(fs.readFileSync('WDB_live_map.json', 'utf8'));
const demos = fs.readFileSync('reference/demos/321746_p14.jsonl', 'utf8').trim().split('\n');
const frame = JSON.parse(demos[0]);

const shapes = map.physics.shapes;
const fixtures = map.physics.fixtures;
const bodies = map.physics.bodies;

console.log("=== DIAGNOSTICS FOR FRAME 0 ===");
console.log("1. frame.capZones:", JSON.stringify(frame.capZones));

const fixtureToBody = {};
for (let bIdx = 0; bIdx < bodies.length; bIdx++) {
    const b = bodies[bIdx];
    if (b && b.fx) {
        for (const fx of b.fx) fixtureToBody[fx] = bIdx;
    }
}

for (const fi of [2, 3]) {
    const f = fixtures[fi];
    const sh = shapes[f.sh];
    const bIdx = fixtureToBody[fi];
    const b = bodies[bIdx];
    
    console.log(`\n2. Fixture ${fi}:`);
    console.log(`   f.sh = ${f.sh}, f.np = ${f.np}`);
    console.log(`   bodyIdx = ${bIdx}, body.p = ${JSON.stringify(b.p)}, body.a = ${b.a}`);
    console.log(`   shape.c = ${JSON.stringify(sh.c)}, shape.w = ${sh.w}, shape.h = ${sh.h}, shape.a = ${sh.a}`);
    
    // Compute World Corners (Qwen's formula)
    const hw = sh.w / 2, hh = sh.h / 2;
    const cos_a = Math.cos(sh.a), sin_a = Math.sin(sh.a);
    const cos_b = Math.cos(b.a), sin_b = Math.sin(b.a);
    
    const localCorners = [
        [-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]
    ];
    
    const worldCorners = localCorners.map(([lx, ly]) => {
        // Apply shape rotation & center
        let sx = lx * cos_a - ly * sin_a + sh.c[0];
        let sy = lx * sin_a + ly * cos_a + sh.c[1];
        // Apply body rotation & center
        let wx = sx * cos_b - sy * sin_b + b.p[0];
        let wy = sx * sin_b + sy * cos_b + b.p[1];
        return [wx.toFixed(2), wy.toFixed(2)];
    });
    
    console.log(`3. Computed World Corners for Fixture ${fi}: ${JSON.stringify(worldCorners)}`);
}