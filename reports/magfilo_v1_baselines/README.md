# MAGFiLO v1.0 - Partial Baseline Results

<!-- mask2former-update-start -->
## Current snapshot: 2026-12-07

**30 completed runs across six methods in this report.**

Mask2Former completed all five seeds (3020–3024)
using the full 368,750-iteration training schedule.

- Validation global PQ: 0.211261 ± 0.017555
- Test global PQ: 0.208687 ± 0.020828
- Validation-selected decoder settings preserved for test.
- All five validation and test result pairs are archived.
- QueryInst results are maintained separately.

The earlier snapshot below is retained for experiment history.
<!-- mask2former-update-end -->

Snapshot: 2026-12-02

**25 completed runs across 5 methods.**

Completed (5 seeds each, 3020-3024):
- U-Net++ + watershed
- Mask R-CNN
- Cascade Mask R-CNN
- HTC
- CondInst

SOLOv2: 0/5 valid results in the previous snapshot.
See GitHub issue #1 for diagnosis.

Mask2Former and QueryInst are not included in this summary.

Metric: test global PQ.
Summary standard deviation uses ddof=1.

Individual validation and test result JSONs are preserved
in `individual/`. All five seeds are retained for each method.

Ground-truth instance counts vary across CondInst seeds.
Split and evaluator consistency remain to be verified.
