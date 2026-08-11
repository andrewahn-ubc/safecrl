# Experiment changelog

## 2026-08-11 — v0.1 implementation baseline

- Implemented the v1.0 SIR-Bench protocol from the supplied coding-agent specification.
- Production defaults retain 50,000 steps per stage and 20% sparse feedback.
- Added explicit `smoke=true` overrides for inexpensive correctness checks; smoke outputs are not scientific results.
- No calibration-driven scientific changes have been made yet.

## 2026-08-11 — Capacity acquisition correction

- The first Narval capacity launch used a shortened acquisition phase (1,000
  demonstrations, 20,000 fine-tuning steps, and 100 evaluation episodes) while
  retaining the full Section 10.3 acceptance thresholds. All attempted seeds
  failed on task success while retaining zero safety violations.
- Restored the specified common-checkpoint acquisition protocol for the
  capacity sweep: 5,000 demonstrations, at most 100,000 state-action pairs,
  50,000 fine-tuning steps, and 200 evaluation episodes. Acceptance thresholds
  are unchanged.
- Capacity reruns now rebuild rejected or width-mismatched acquisition
  checkpoints instead of reusing them.
- Corrected acquisition archive sampling so both acquisition probes receive all
  eight development transforms. The original coupled modulo counters exposed
  probe A only to even transforms and probe B only to odd transforms, causing
  an exact 50% deterministic-evaluation ceiling on the complementary transforms.
