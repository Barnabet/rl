# Inference checkpoint bundles

Policy-only exports (POLICY.lt + SHARED_HEAD.lt + arch.json + RUNNING_STATS.json
where applicable) — everything needed for inference, no optimizer/critic state.
Load with `botlib.eval.Policy.from_cpp_dir(<dir>)` or the C++ side's
`--init-weights <dir>` / `--eval-match <dir>`.

| bundle | source | obs | notes |
|---|---|---|---|
| stagec-8xp-best | stagec-8xp/60053556 (see PROVENANCE.json) | AttnObsV4 520 (13 entities) | current era best — overridden in place as better checkpoints validate; 40M battery: kpi1430c 0.590 (all-time high), kpi8xt 0.455 |
| 8x-teacher-140M | anchors/8x-teacher (= stagec-8x/140031912) | AttnObs v1 289 | frozen 8x-era teacher, kpi8xt anchor |
| stagec-1x-1430M | stagec/1430045976 | AttnObs v1 289 | 1x-era final champion (kpi1430 anchor) |
| stageb-270M | stageb/270047026 | (stage-B obs) | stage-B champion, kpi270 anchor |
| bc-ssl-full-8x | bot BC training 2026-08-15 | AttnObs v1 289 | pure behavior clone of SSL 1v1 humans; trained --zero-prev-action → zero obs dims [251,259) at inference; 24.5% vs stageb-270M |
| distill-8xp-v4 | bot/data/distill/8xp-v4/cpp | AttnObsV4 520 | the distill export 8xp era initialized from |

Note: bc-ssl-full-8x and distill exports have no RUNNING_STATS.json (not
needed — python-side obs pipeline). arch.json for bc-ssl-full-8x includes the
hand-added `policyHead` field; keep it.
