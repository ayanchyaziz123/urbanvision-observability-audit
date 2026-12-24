# Research progress: major revision

Running log of the revision. Newest entries first. Each entry: what was done, outputs, decisions.

## 2026-12-24 — Phase 0: audit and plan

- Preserved the submission version as git tag `v1-asap-submission`.
- Measured resources: Apple M2, 8 GB RAM, 4.4 GB free disk; chip ≈ 170 KB; embedding ≈ 0.17 s per
  chip for four encoders; CLIP weights must be re-downloaded.
- Re-verified all abstract numbers against `results/tract_audit/indicators.csv`: all match.
- Coverage facts: median tract coverage 36.6%, 76% of tracts with 1–2 chips, 9.8% ≥ 90% covered,
  466.6 km² of study-tract area (~9,300 footprints for a full 224 m lattice).
- Fay–Herriot fission currently uses 8 replicates.
- Existing temporal test pools overlapping (2019→2021/22) and non-overlapping (2017→2022) windows.
- Top-up imagery: only 3 test chips downloaded (2021); not used in any analysis.
- Fine-tuning script written and smoke-tested earlier; the full run has not been executed.
- Wrote `REVISION_PLAN.md` (experiments E1–E12, confirmatory hypotheses H1–H5, storage options).

**Decisions recorded**
- Confirmatory encoder: CLIP; confirmatory holdout: spatial blocks; practical threshold ΔR² = 0.05;
  Holm correction over H1–H5. Declared before any revision experiment.
- Revision outputs go to new folders (`results/revision/`, `src/revision/`, `paper_rev/`); no existing
  file is overwritten.

**Waiting for**
- Approval of the plan (Batch 1 on existing data).
- Storage choice for new imagery (external drive / streaming / freeing space).
- Lima study full text (literature).
