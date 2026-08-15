# Training-Implementation Audit — 2026-08-14

Commissioned by Louis during the 8xp cutover window. Question: **what explains,
after ~1.5B steps, (1) lack of precision, (2) inability to read bounces, and
(3) stumbling/"tripping" inside the goal cavity?** Four parallel audits: obs/
ball-pred pipeline, action space, PPO numerics, arena-geometry obs. Full agent
reports are summarized here; file:line evidence is preserved in each section.

**Meta-conclusion:** the pipeline is essentially bug-free at the plumbing level
(C++/Python parity real, no action delay, GAE fixes still in place, mirroring
correct). The three symptoms are explained by a small number of DESIGN
decisions, most inherited from community defaults, plus one genuine off-by-one.
Nothing found blocks the 8xp cutover; the launch config stays byte-identical.

---

## Symptom 1: lack of precision

Ranked causes (all confirmed with live numbers, none are "bugs" per se):

1. **Entropy bonus ≈ 80–90% of the whole policy gradient.** ent 0.008 ×
   entropy 0.68 ≈ 0.0054 vs |policy surrogate| 0.006–0.007 in the live log.
   Entropy pinned at 0.67–0.68 (perplexity ~21/90 actions) since ~15% into the
   8x era — a bonus-gradient equilibrium. The policy cannot commit to precise
   sequences; sampled play (training AND default eval) executes through
   ~21-way noise at every decision.
2. **Bang-bang action space.** All analog axes have 3 levels {-1,0,1}. One
   full-steer decision at speed = 8–12° of heading; a 5° correction is
   sub-quantum, reachable only by overshoot/dither — which sampling corrupts.
   LUT coupling quirks: cannot jump while steering, aerial rows force
   throttle=boost, flips force handbrake.
3. **15 Hz decisions, action held 8 ticks.** 1–1.7 ball radii of travel per
   decision at speed; contact-point placement below that scale must come from
   setup several decisions earlier. Jump-hold height has 3 quanta.
4. **bf16 training-forward blur.** Under autocast the obs hit the first Linear
   in bf16: ~9 uu positional resolution mid-field, ~18 uu at the back wall.
   The gradient cannot see distinctions the deployed fp16 net (~1–2 uu) can
   express. Critic output also bf16: ulp 4–5× one fine-shaping step.
5. **Advantage SNR collapse for fine distinctions.** fp16 critic values feed
   GAE (quantization noise ≈ entire fine-shaping signal ~1e-3 standardized);
   no advantage normalization anywhere; rollout(fp16) vs learn(bf16) forward
   mismatch puts a permanent noise floor under the PPO ratio that randomly
   flips gradient signs on small-advantage samples.
6. KL controller regulates MEAN KL 0.018, dominated by coarse-event and
   dtype-noise KL; fine refinements get the leftovers.

Clean bill of health: LUT C++/Python bit-identical; no hidden action delay;
gradient accumulation mathematically exact (loss scaled per microbatch, clip
once per batch); old GAE bugs verified still fixed.

**Latent landmine (fix at next rebuild):** guiding-policy loss is NOT
microbatch-scaled (PPOLearner.cpp:291-294) — if --guiding-policy is ever used
with --minibatch it lands ~64× too strong. Inactive today.

## Symptom 2: cannot read bounces

1. **CONFIRMED DEFECT — ball-pred sample off-by-one.** prediction[0] is the
   CURRENT ball state, so samples land at t=0/0.5/1.5/2.5/4.5s, not the
   designed 0.5/1/2/3/5s (V2Obs docstring and obs.py:20 comment lie; C++
   faithfully ports the quirk). 6 of 30 pred dims duplicate the ball entity =
   zero information, and the intended t=1.0s sample — squarely in the bounce
   landing window — does not exist. Every era ever trained saw this.
2. **Sampling geometry misses landings.** Typical clears land 0.7–2s out,
   i.e. inside the 0.5→1.5s or 1.5→2.5s gaps; sub-second later hops can fall
   entirely between samples. Nothing encodes time-to-ground or landing point.
3. **Engine is clean:** true RocketSim re-sim incl. spin and bounces, refresh
   every env step, touch-invalidated same step, staleness ≤66.7ms. The physics
   is right; the net is shown too little of it at the wrong times.

## Symptom 3: tripping in the goal cavity

1. **onGround/hasFlip flicker on net-floor seams (most likely).** onGround is
   a raw 3-of-4 wheel-raycast threshold, no debounce; driving the goal-line
   lip/sloped junction flips obs to airborne+flip-available, whose training
   mass is open-field jumps → policy fires flip/air-control into the floor
   6cm below = the visible stumble. No height-above-surface feature exists to
   disambiguate.
2. **Raw-position OOD.** ZERO explicit geometry features in any obs era (no
   wall/post/goal-plane distance, no in-cavity flag). |y| in the cavity → 2.2–
   2.6 coef units, visited in only ~1.4% of per-car replay-reset states (other
   setters never spawn there) → policy runs off-manifold exactly there.
3. **Ball-pred ignores scoring.** The pred arena has no goal callback: samples
   show the ball bouncing around INSIDE the net up to 4.5s into states the
   episode can never reach — unusual inputs + value noise near goal planes.
4. Minor: 0.17–0.41% of replay frames start already-scored (instant
   termination, wasted resets); in-goal replay spawns can start with a
   suspension jolt from mesh interpenetration.
Position encoding itself is clean: no clamping/saturation anywhere; mirroring
(incl. cavity, pads, pred) verified correct.

---

## Fix plan by intervention class (proposed, NOT executed)

**A. Config-only, mid-8xp-era safe (discuss after baseline readout):**
- Entropy anneal 0.008 → ~0.004 staged (with income pre-trim discipline), or
  an entropy-target controller. Cheapest, largest expected precision effect.
- Use the existing --argmax flag for precision-sensitive film/evals to
  separate "policy can't aim" from "sampler ruined the frame".

**B. Code, mid-era compatible (no obs/ckpt shape change; rebuild + restart):**
- fp32-force first encoder Linear + policy/critic heads (autocast exclude).
- Run the GAE critic pass in fp32.
- Recompute rollout logprobs through the training dtype path (ratio=1 at
  epoch 0).
- Microbatch-scale the guiding loss (latent bug).

**C. Obs-shape changes (the "obs-v4" bucket, next era boundary):**
- Re-time pred samples (drop t=0 duplicate; front-load 0–2s) + explicit
  (time-to-bounce, landing x/y, post-bounce speed) features + pred-scored
  flag frozen at the goal plane.
- Geometry features: signed distances to walls/ceiling/goal planes/posts,
  in-cavity flag (~6–10 globals or a goal entity).
- Wheel-contact count (0–4) + time-since-ground (debounced onGround).
- Short action history (2–4 frames).

**D. Action/arch era (biggest, furthest out):**
- Finer analog grid (5-level steer/pitch) via expanded LUT or factored
  multi-discrete head (also removes coupling quirks).
- Tick skip 8 → 4 (30Hz): halves every control quantum; re-derive gamma,
  ~2× inference cost per sim-second.

Sequencing note: 8xp launches byte-identical (pad A/B integrity). A is one
config discussion away; B wants one rebuild+restart window inside 8xp; C
defines obs-v4; D is its own era.
