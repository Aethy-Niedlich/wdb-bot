# WDB-BOT DECISIONS LOG
Architecture lives here, not in chat. Status: [VERIFIED]/[APPROVED] in force · [OPEN] pending ·
[SUPERSEDED] dead. Change rule: entry + gate + budgeted experiment. Only Aethy applies edits.

## 0. SUPERSEDED
- Rust sim (lib.rs, rust/, PyO3) as env; SCALE=6.81, GRAVITY=-1.47 y-up, radius 2.0, force 50,
  3-tick repeat, (3,3,2,2)/MultiDiscrete heads, N_ACTIONS=36, 37-dim obs, action-change penalty,
  per-step JSON snapshots, lhid/lht as ball credit.
- "Cross-engine tick-exact" claim (browser vs Node FP drift is chaotic, ~1e-1 by tick 300).
- "All gates passed" as a claim.

## 1. ENGINE FACTS [VERIFIED from bonk-core.mjs + gates]
fps=30, substeps=1 (from viewer's own call, bi=30). Pure step(state, inputs, admin, fps,
settings, sub) -> state. World is DESTROYED at end of step (no post-hoc raycast).
gravity +20 y-DOWN; ppm 12; world x[0,60.833] y[0,41.667]; player radius 1.0; move force 12
(x0.7 heavy); heavy scales density x(1+3.7*stamina) to 4.7x; disc fric 0.001337 rest 0.95;
linDamp 0.01 angDamp 3.4; bullet CCD.
Inputs: [count:u16][slot:u16][tick:u32][flags:u8]; bits 1/2/4/8/16/32 = L/R/U/D/heavy/grapple.
Countdown: ftu 90 -> -1 (91 steps), forces AND R.Step gated on ftu==-1 => inputs inert.
  Mask ftu > -1 (== rl < 91 for round-start clips). NOT ftu > 0.
Jump: up && |vy|<4 && downward raycast(radius+0.15) hit -> vy -= 10.
Grapple: NO AIMING. Omnidirectional nearest valid surface. QueryAABB +/-10; skip
  type!='phys' || capzone || noGrapple || body.fz.on. DOES NOT skip death fixtures —
  the DeathBall (d:true, ng:false) IS grappleable; that is the entire game loop.
  circle d = |center-player| - radius; polygon d = dist to closest edge point; sort by d;
  pick first with (innerGrapple OR player outside via TestPoint). Gate: stamina a1a > 500.
swing = {b: HIT BODY arrayID (index into physics.bodies), p: BODY-LOCAL [x,y], l: attach dist}.
  Grapple runs in ue() BEFORE the substep loop => swing.p is local to the PRE-STEP (frame t)
  body transform. Transform with frame t, NOT nextFrame (ball moves ~0.5-0.7 units/tick).
Lethality: contact with death:true fixture. Ball's only physical fixture is the lethal circle
  r~1.0417; spike fixtures are np:true (never created).
Goals: ball enters capZone of capType X -> all teams != X die. Contact-driven, not progress.
capZone fields: ty=capType, p=progress, l=limit(x30), i=FIXTURE index, o=owner, ot=owner at
  capture, f=fuse(-1 idle, 20 on complete, counts to 0 then kill).
Flags live on FIXTURES (n,f,d,np,ng,ig,sh,fr,re,de); sk lives on SHAPES. Join fixture.sh.
ss shrink: W(S) returns FIRST matching entry else false. REPLACE, never multiply.
  bx: half-width = ss/2 (h NOT shrunk). ci: radius = ss.
  Regenerated each tick when ftu<=0, only sk==1: bx a=i-0.03 floor 1.0; ci a=i-0.015 floor 0.5.
JSONL demos do NOT carry per-tick bodies. static target -> MAP bodies[sw.b]; ball -> frame.ball.
fixtureToBody must include DYNAMIC bodies (else the ball vanishes). No (0,0) sentinel.

## 2. ARCHITECTURE [APPROVED]
D1 headless real engine replaces Rust sim. D3 decide every tick (k=1, 30Hz).
D2 obs = entity-set encoder, y-down, ball by name 'DeathBall' (fallback: dynamic body owning a
  death fixture), opponents <=8, sparse slot IDs NEVER a feature (is_self/ally/enemy + slot
  permutation aug). grounded := |vy|<4 AND ray-hit (EXCLUDE up — label leakage).
D4 mixed resets: round-start >=50% (createNewState + official map; ftu=-1 skips countdown;
  cache post-countdown state per (map, spawn assignment)); replay-state 25-40%. Terminate on
  fte -1 -> >=0 flip (goal tick KEPT, banner excluded); fte===0 safety net.
D5 reward: win +100 / own death -10 UNCONDITIONAL (independent of swing.b credit wiring);
  kill credit K_k*(c0+(1-c0)*A), c0~0.1, A via swing.b===ballIdx within tau 45-90 ticks;
  losses never attenuated; potentials Phi(terminal)=0; bootstrap ONLY on T_max truncation,
  never on goals. alpha=0.
D6 plain BC on all labelled frames until >=300 clips + offline critic EV>=0.5, then mild
  advantage weights (clip +/-1). Keep deaths for critic; mask post-death + countdown frames.
  Then critic warm-up -> anchored PPO + backplay -> self-play league. DAgger impossible.
gamma stage-level constant = 0.4^(1/Delta_k); 1v1 Delta=800 -> 0.9989; teams 1281 -> 0.9993;
  lambda~0.97, PopArt, T_max>=2000, anneal between stages only.
Action head: SINGLE Categorical, capacity 32, content = frozen observed masks (26 seen).
  obs stores RAW 6-bit mask (0..63) of last APPLIED action; policy emits vocab ID (0..31);
  action_codec maps id<->mask. NO MultiDiscrete.
Latency: RL-only 0-8 ticks (ramp from 0-2), last 8 SENT actions in obs — DEFERRED to obs.v2.
Resets/eval: round-start + held-out replays; log reset descriptor. Variant map = EVAL-ONLY OOD.

## 3. CONTRACT A — obs.v1, OBS_DIM=122, float32 [BLOCKED, see §5]
Layout manifest reference/obs_v1_layout.json is the single source of indices; NO hardcoded
offsets in builders or tests. Manifest is a CONTRACT: architect-owned, hash-pinned, version-bumped.
Null safety: ban `||` / `or` defaults where 0 is valid (a1a, rl, ftu, prevMask, team, p,c,w,h,r,a).
  JS `v == null ? d : v`; Python `d if x is None else x`. Guard null array elements.
  ego_slot out of range -> zeroed 122 buffer.
Sentinels: no_swing [0,0,0,0]; no_grapple [0,0,2,0,0] (d/R_g=2 <-> 20 world units).
CORRECTED constants (Gemini's draft had the ppm bug): L = 500/ppm = 41.666666666666664;
  v_s = sqrt(2*20*L) = 40.824829046386306. R_g=10, grounded_vy_max=4, grounded_dist_max=1.15,
  grapple_min_a1a=500, grapple_max_dist=10, n_rays=24, rl_norm=2000.
CORRECTED slices (sum 122): ego 0-17, entity_mean 17-28, entity_max 28-39,
  ball_hazard 39-41 (g_min,t* — NOT "mode_flags"), lidar 41-113, grapple 113-118,
  round_context 118-122 (4 fields; reserved_pad removed).
Grapple skip list: !f || f.np || f.ng || isCapZone(i) || body.fz.on || (inside && !f.ig).
  DO NOT skip f.d.
Internal-origin rays (bx AND ci) -> no-hit, matching Box2D.

## 4. GATES
[PASS] Node-internal: determinism (200 ticks), snapshot round-trip (100), purity.
[PASS] revised cross-engine viewer_diff: short-horizon <1e-6 (t<60) = 6.285e-7; decision tick
  +/-1 (311 vs 312); alive-set@100 identical. Full-clip bit-exactness NOT claimed.
[PASS] FIX1 reward: forced-win +100 row; 224 eps 47.3% win (z=-0.80); 10 reruns 46.4-56.7%
  within ~2σ (sd 3.34%). [PASS] FIX2 ledger arithmetic closes.
[PASS stub] FIX3 bridge 7262 steps/s/core W=1 K=32.
[OPEN] C2 full certification: L1 engine oracle (Box2D RayCast/QueryAABB with userData+isSensor
  +fz.on as step sets them, plus RECORDED attaches) + L2 obs.mjs vs obs.py parity <=1e-6 +
  L3 local self-check (non-gating). Attach tolerance <=0.05 units AND |pred_d - sw.l| <=0.05.
  Scope: ALL official clips, ALL slots, printed denominators, zero-coverage = FAIL.
[OPEN] leakage: max single-feature input-bit accuracy < ~0.98, before ANY BC run.
[OPEN] null-agent CI: zero-action and random must not win/score, before PPO.
[OPEN] real-obs bridge: >=1.5k steps/s/core, ray cost <=10% of tick, W-scaling efficiency.
[OPEN] Python-IPC scaling: W=2 aggregate only +8.5% over W=1 => single Python driver serializes;
  ThreadPoolExecutor fix claimed, unconfirmed with real obs.

## 5. OPEN DEFECTS — Wave 0 freeze BLOCKED (found in Gemini Contract A v2)
B1 manifest L=500 (pixels) and v_s=141.42 carry the ppm bug -> corrected values in §3.
B2 A5 skips f.d -> DeathBall never grappleable; also contradicts A6. Remove f.d from skip list.
B3 C6 transforms swing.p at nextFrame; must be frame t (pre-step). ~10x the tolerance on ball.
B4 manifest drops hazard g_min/t* and halves round_context; restore per §3 (still 122).
R1 C4/Wave2 reintroduce MultiDiscrete([3,3,2,2]) / N_ACTIONS=36 -> [SUPERSEDED], use Categorical(32).
D-GAP demos lack per-tick ftu and ss -> patch harvest to emit both (+team), re-harvest,
  assert frame counts unchanged (field-only regression check).
Draft test defects already issued: c2_full_matrix.mjs A1-A13 (incl. the `else attachMatched++`
  false-pass, vx/vy vs xv/yv NaN, hardcoded a1a=1000, others dropped, ss multiply, ball
  double-count with magic 1.0417, 1.5-unit tolerance, self-consistency-only, variant-only scope);
  test_obs_parity.py B1-B7 (wrong map for variant replay, others into physics.bodies,
  `if name == "main"`, per-frame subprocess, independent defaulting, 100-frame scope).

## 6. COMPUTE + OPERATING RULES [MEASURED]
codespace 2 cores / Colab 2 / Kaggle 4; Node preinstalled on all three; internet ok on all.
CPU is the scarce resource, not GPU. Kaggle = rollouts + long PPO; Colab = BC + eval;
codespace = gates/dev. K>=32 envs/worker, W=cores-1 (pending IPC-scaling confirmation).
No JSON in the per-step hot path; Node owns all state, sends only Float32 obs.
Kill mean-vs-p50 tail (cache map + post-countdown states, reuse typed arrays). Async
double-buffer only if tail >=3x p50 at operating K with real obs.
Checkpoint every 10-15 min FULL state (model, optimizer, PopArt, normalizer, RNG, opponent pool,
stage, step counter) + kill-and-resume test. Idempotent setup <=5 min. PRIVATE storage only.
6-10 hypothesis-budgeted runs/week with stop rules. Keep last-3 + best.
Spend order: local CPU gates -> BC overfit (CPU) -> full BC (GPU ~1h) -> closed-loop eval ->
PPO smoke 2M -> backplay stages. No GPU before gates; leakage before BC; null-agent before PPO.
KM: left-truncated (delayed-entry) once rl_start varies; current 8 unaffected.

## 7. DATA
7197 frames: official 1v1 8 clips / 5786 (mid 80622); variant 1 clip / 1411 (mid 955838, EVAL-ONLY,
geometry differs: 7 vs 9 bodies, 16 vs 18 solid fixtures). 26 action masks. KM round ~790 ticks.
No opening frames yet (all clips start rl 95-411). Targets: >=100 official 1v1, >=30 with
rl_start<=30, >=50 decided, ~30 own full-round replays (2 clips/round, 2nd ~10s after 1st;
re-sim A to B's start, require exact equality; tag source=own, weight ~0.3x).
Skill filter: NEVER level/guest (pros use alts/guests). Use map id + session length (sum scores)
+ behavioural quality (goal causation via swing.b, grapple uptime, stamina discipline).
Harvester emits reference/demos/<tag>_p<slot>.jsonl + <tag>.meta.json.

## 8. EXECUTION (Gemini waves) + OWNERSHIP
Wave 0 freeze: corrected manifest + ss rule locked (see §1) -> architect sign-off.
Wave 1: DS-1 obs.py/obs.mjs to Contract A v3; CG-1/CG-2 action_codec + opponents (+y DOWN);
  QM-1/QM-2 full L1+L2 matrix + adversarial parity. Exit: C2 closed AND leakage passed.
Wave 2: DS-2/3/4 bridge, node_env, imitation->bc_pretrained.pt->PPO; QM-3 action round-trip,
  termination codes, GAE truncation math. Exit: null-agent + real-obs bridge gates passed.
Ownership: Gemini = contracts/manifest (frozen, hash-pinned). DeepSeek = obs.py, obs.mjs,
  bridge_worker.mjs, node_env.py, policy.py, imitation.py, main.py, config.py.
  ChatGPT = action_codec (py/mjs), opponents.py, map_parser.py.
  Qwen = c2_full_matrix.mjs, test_obs_parity.py, tests/* ONLY. Never edits implementation.
  Aethy = the only one with repo access; applies every change.

5. OPEN DEFECTS & WAVE 0 FREEZE STATUS
CONTRACT A v3.2.1: [TEXT-FROZEN] (Qwen signed). 
Freeze clears pending: DS-0 raw-byte manifest commit + P6 9-clip report + CG-3 map report.

RESOLVED IN v3.1 / v3.2 / v3.2.1 (All verified by Qwen):
- B1-B4: [CLOSED] Constants, slices, grapple filter, CPA math.
- B5: [CLOSED] obs[121] ftu>-1 inert flag.
- B6: [CLOSED] v_s exact float64 pin (40.8248290463863).
- R1: [CLOSED] Categorical(32) / 26 masks.
- P4: [CLOSED] layout_hash = sha256(verbatim file bytes).
- P5: [CLOSED] PB1-PB7 reserved for parity tests.
- P6: [CLOSED] D-GAP 9-clip tuple invariance + 7197/7197 coverage.
- P7: [CLOSED] Leakage probe <0.98 + lift <0.02.
- C-PINS 1-5: [CLOSED] Team scores, termination priority, multi-ball, full 122-dim table, lidar predicates.
- MINOR 1-3: [CLOSED] Grapple stamina sentinel, prevMask=0 during countdown, grounded ray filter.
- MINOR-2 (v3.2.1): [CLOSED] Null-safe prev.ftu guard (mirrors obs[121] in both JS/Python).

P8 [OPEN - PROCESS]: Contract-version inventory (tag impl files/checkpoints with contract version).
SEAT-CHANGE PROTOCOL: Any co-driver swap requires ledger entry + §8 ownership update + re-gate in-flight deliverables.

GLM-5.3:      rubric PASS (26-tuple w/ 32 + 0 visible) | disclosure partial | drift PENDING | access CLOSED
MiniMax M3.1: rubric PASS | disclosure EXPLICIT | drift PENDING | access CLOSED (4000cr/wk, 22cr/relay @max)
Kimi K3.1:    NOT RUN | throttle ~21:30 logged | off-peak retry once
CROSS:        reconstructed 26-sets DIVERGE -> P9 vocab.json paste mandatory
RUBRIC FIX:   ban or-as-default, not boolean or in guards
FREEZE CLOCK: DS-0 + CG-3, not the bake-off

P9 [OPEN — rewritten after Aethy caught a verifier-hallucinated path]:
The 26 observed masks are enumerated in NO evidence (not §7, not relays, no repo file;
reference/vocab.json does not exist). Fix: DERIVE the distinct-mask set from
reference/demos/*.jsonl (denominator printed: distinct count over 7197 frames), pin the
enumeration in §7 (optionally create reference/vocab.json as a NEW frozen artifact),
gate: re-derivation == pin. Seat task 1 for the bake-off winner: reconcile their
OBSERVED_MASKS against the pinned list; version-bump on divergence.
VERIFIER DEFECT LOG: Qwen asserted reference/vocab.json from Gemini's prose mention of
"vocab.json". Path invented. Caught by Aethy (Edit 3). Rule reaffirmed: no artifact
claims without evidence — including mine.

§9 RECONCILIATION (Wed Nov 18, Qwen verifier):
- Contract A v3.2.1 NORMATIVE (TEXT-FROZEN, signed). Old Contracts A/B/C (MultiDiscrete/36,
  pre-B2..B6) [SUPERSEDED]. Google AI Mode plan [SUPERSEDED] (skipped Wave 0/D-GAP/gate order).
- DS-1/CG-1/CG-2/CG-3 outputs [SUSPECT]: pre-freeze, superseded epoch; re-gate via QM-1/QM-2
  before downstream use. CG-3 MAP FACTS epoch-independent, reusable once pasted.
- Spend audit: ZERO BC/PPO/GPU under the plan; §6 order intact.
- Kimi K3.1 [ACCESS-FAIL] 0/3 sends; set aside; not a quality fail.
- Bakeoff: T0 drift PASS both, answers audited vs §1/§3; T1/T2 tie; T3 pending; ladder T0-T5.
- P8 inventory + P9 vocab derivation OPEN. A1/B1 = expected-failure baseline for re-gate.

§10 SEAT DECISION (T5, Wed Nov 18, Aethy + Qwen):
CO-DRIVER SEAT = GLM-5.3 (z.ai). Reason: quality TIED T0-T4 (drift 2/2; rubric 7/7 both;
  T3 5/5 both; vocab counted 26 both; availability 3/3 both); tie broken on OPERATIONAL
  reliability: GLM plain-chat unmetered / daily-reset, no ritual; MiniMax supply depends on
  daily check-in (400/d, 1000 d4&7, missed day resets streak) which Aethy's measured memory
  profile predicts she will forget. MiniMax = BENCH/backup + casual; re-benchmark later.
P9 divergence PROVEN: GLM {37,38} vs MiniMax {49,50}; neither canonical; derive true 26 from demos.
NEXT: tell Gemini reassign CG-1/2/3 rework to GLM-5.3; CG rework vs v3.2.1; DS-0 D-GAP + manifest
  (Qwen hashes bytes); P9 derive; QM-1/QM-2 re-gate (baseline A1/B1); then Wave 2/3 gated.
  MiniMax had such a sweet farewell, like, OMG I can't... Too much personality!! -Aethy
  §10 AMENDMENT: MiniMax check-in failure mode is SCHEDULABLE (cron_create/Scheduled), not inherent;
automation degree unverified from verifier seat. T5 UNCHANGED (Aethy's call; GLM no-ritual path
strictly lighter; both accepted). Re-benchmark MiniMax when cron gap closed, per its farewell.

§11 DEPLOYMENT/EVAL/HARVEST HORIZON (third-party: MiniMax M3.1-Flash, bench; facts read
2026-11-18; WDB-fit = inference). PARKED; zero budget spent; revisit post-Wave-2.
D-DEP1 [OPEN] in-tab deployment pattern (BonkCloneAi per MiniMax; repo unconfirmed by Qwen,
  console-script pattern corroborated via LEGENDBOSS123/Bonk_Commands). Export gate:
  checkpoint -> plain-JS MLP -> in-tab vocab ids == action_codec.py, same manifest hash.
  AMEND: parity vs obs.mjs on IDENTICAL serialized state (live browser/Node sims diverge, §0);
  private/consented rooms only.
D-DEP2 [OPEN] eval-lab candidate (PixelMelt/bonk-server, profile-verified). Fidelity-gate vs
  official headless FIRST (§0 Rust lesson). AMEND power: n=100 SE=5pp -> 55/50 NOT separable;
  ~800 paired for 5pp @80% power, or <=100 for >=15pp, or sequential.
D-DEP3 [OPEN-RISK, PARKED] websocket label oracle (PixelMelt/MerinPrime BonkBot). Preconditions:
  ToS + consent of every human + private-only, never public automation. Likely FAIL on state
  completeness (packets lack ss/ftu/fixture flags, §1/§7). §2 "DAgger impossible" scoped to
  replay-only labels. Ethics line kept intact per MiniMax farewell note.
D-DEP4 [OPEN — CONDITIONAL] volunteer live-match IL: consented private rooms only; ToS review
first; re-sim equality gate; skill filter + source=volunteer tag + down-weight; PRIVATE storage;
consent recorded + revocable. Public-room sniffing / non-consented players = never.
Icarus = volunteer #1 candidate (eval + consented IL at stage 2).

§11 ADDENDA — D-DEP4 amendments (third-party: MiniMax M3.1-Flash, bench; reasoning
2026-11-18; contract-grounded vs inference marked per line). NOT YET ACCEPTED — Qwen
to verify and accept/reject; same standard applied to my D-DEP1/2/3 drafts.

D-DEP4a [OPEN] state-completeness probe GATES D-DEP4. A recorded volunteer frame is
  only usable if the 122-dim obs can be REBUILT from the capture; if ss / fixture flags
  are not recoverable, the action label has no state to attach to. Probe: fetch map JSON
  for dbid 80622 (static, ToS-neutral) and check ss (per-shape), ftu source, and fixture
  flags (d,np,ng,ig,sh). Gate: PASS -> static state = map + per-tick ball/player/timer,
  D-DEP4 proceeds; FAIL -> D-DEP4 CLOSED on state completeness, NOT on ToS. Budget: 1
  session, offline, zero live traffic. Same probe as D-DEP3a; gates D-DEP3 AND D-DEP4.

D-DEP4b [OPEN] eval/IL separation rule. Icarus is listed as eval opponent AND consented
  IL source at stage 2; once source=volunteer frames enter training, any match where that
  volunteer is the opponent is contaminated. Rule: such matches are scored IN-SAMPLE and
  excluded from held-out eval. Held-out eval = non-donating opponents + scripted baselines
  + self-play + held-out replays. Tag makes this a filter, not an audit. Gate: every eval
  report prints n_in-sample vs n_held-out.

D-DEP4c [OPEN] numeric re-sim criterion (REPLACES "require exact equality"). Browser-
  recorded initial state vs Node re-sim is not bit-equal; cross-engine bit-exactness is
  SUPERSEDED (§0). Replace with: re-sim from the recorded initial state IN NODE, require
  trajectory agreement over K ticks (max |dpos| <= 1e-6, |dvel| <= 1e-6, K = 60).
  Preferred variant: capture the initial state natively from the Node engine, which makes
  the criterion exact by construction. Gate: no clip enters the dataset without a pass.

D-DEP4d [OPEN] revocation semantics, defined BEFORE the first session. (1) On request:
  delete raw recordings within a stated window AND exclude those frames from the next BC
  run (source=volunteer tag = filter, no new infra). (2) Consent text states whether
  checkpoints already trained on their data are in scope — default: no published checkpoint
  trained on a revoked volunteer's data without a re-run excluding them. (3) Consent record
  stored separately from the dataset, PRIVATE, revocable. Gate: consent form carries all
  three; a revoke request is executable with the tag alone.

D-DEP4e [OPEN] free instrumentation + north-star metric. Volunteer sessions are the only
  source of real input-lag/jitter in the target environment -> record per-tick input arrival
  jitter and action->applied delay; feeds obs.v2 (last-8-sent-actions, RL-only latency
  0-8 ticks) and D-DEP1 transfer. North-star: voluntary rematch rate / rounds played /
  session length, not win rate alone — the project goal is a bot people choose to play
  again. Gate: harvest records lag+jitter stats and rounds-played per session.

D-DEP4f [OPEN] keep the two ToS reviews SEPARATE. D-DEP4's question (automated play +
  consented recording, private rooms) is narrow; D-DEP3's (websocket protocol reverse-
  engineering) is broad. They clear independently and D-DEP4 must not be blocked on
  D-DEP3's verdict. Gate: two reviews, two verdicts.

D-DEP4g [MINOR] down-weight by skill alone can suppress exactly the rare-state coverage
  volunteers provide. Prefer stratify-by-state-quality with skill as a cap, not a uniform
  down-weight.

§11 ADDENDA ACCEPTED (MiniMax M3.1-Flash, bench; Qwen verified Wed Nov 18):
4a +fz.on static/dynamic probe; 4b as written; 4c +recorded per-tick browser pos/vel as
comparison target, Node-native initial state for round-start sessions; 4d as written;
4e as written; 4f as written; 4g [MINOR] stratify-at-BC-weighting. All PARKED, zero budget.