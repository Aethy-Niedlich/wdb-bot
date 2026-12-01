import fs from 'node:fs';
import { OBS_DIM, buildObs } from './obs.mjs';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const outBuf = new Float32Array(OBS_DIM);
buildObs(req.state, req.egoSlot, req.prevAction, outBuf, 0);
console.log(JSON.stringify(Array.from(outBuf)));