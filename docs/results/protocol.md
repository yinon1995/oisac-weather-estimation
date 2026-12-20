# Gate 02 comparison protocol

Frozen before held-out predictions, following Gate 01 commit f60bf067d0f1c7b475700a8a13d77ca57af934b1.
The revised recurrent-network extension was approved on 17 December 2026.
The assignment requires a verified implementation on real observations, extension,
comparison with prior work, failure analysis, reproducibility and disclosure.
Instructor guidance prioritizes recurrence and local references. The revision commits
to paired events, retraining and a reset control. The following statistical and
engineering choices specify that comparison. Hybrid and cross-region tests are outside it.

## Cohort and intervention

- Reuse OpenMRG v1.1, directions 527, 529, 569, 651, frozen calendar and masks.
  UTC windows start every ten minutes. Use 60 complete radio pairs and the equal
  mean of complete assigned gauge depths times six. Preserve flags, gauge sets and
  the six-dry-hour block definition. No new exclusions or removal of peaks.
  Cuts are 26 July 17:50 and 13 August 09:30 UTC, 2015. Require unique keys,
  disjoint blocks and exact agreement with Gate 01 on development features and targets.
- Native means unchanged reported RSL. Observed tenths include both 0.3 and 0.4 dB
  spacings. Apply additional digital bins directly to each raw reading before
  extrema. In hundredths of a dB, edge a = −15, width w = 60, 120 (primary),
  240 (secondary stress only). Return (a + w floor((round(100P) − a)/w) + w/2)/100.
  Require decimal reports within 0.00001 dB, validate half-open edges, nesting,
  midpoint errors and loss of distinct codes on training data. Never quantize TSL.
  A separate fixed-weight sensitivity check shifts a to +15 at every width.
  Neither phase estimates a hardware transfer function.
- Reuse native models. Retrain carry and reset at every unshifted width on the
  same records, initial weights (11, 29, 47), native training scales and schedule
  as Gate 01. Use the same weighted loss, Adam, 60 epochs, 24-step truncation,
  chronological lanes and earliest minimum validation RMSE at training resolution.
  Replay seed 11 for both policies at 1.2 dB. Clear state at radio gaps, link
  and split boundaries, also at each ten-minute input for reset. A missing
  label suppresses loss and scoring only. Seal all fits before scoring.

## Estimands and inference

- Score the same eligible keys for each condition from a fresh chronological
  stream. Pool pairs equally within a fit. Average scores over starts, never
  predictions for primary comparisons. Use unclipped estimates, RMSE and
  estimate-minus-gauge bias in mm/h, divided by positive subset mean for
  NRMSE and NBIAS. Omit normalized dry scores. Report positive fraction
  and mean positive part for dry observations.
- Fixed change F−N, matched residual M−N, gain F−M. Give signed bias changes,
  including M−F. Interaction is reset change minus carry change in NRMSE,
  matched first, fixed second. Positive means relative mitigation if there
  was degradation. Also give absolute scores. Separate light (0 < rate ≤ 2.4
  mm/h), stronger and dry by gauge, allowing 1e−12 at the light upper edge.
  Contrast light minus stronger changes in both units.
- Draw 10,000 sets of 25 whole test blocks with replacement (NumPy PCG64
  seed 20261217, integer indices in ascending block order). Share draws
  across links, dry margins, conditions, subsets and starts. Recompute pooled
  scores including denominators each time. Apply Mathematical Model Eq. 45
  using rank 9500 of absolute maximum centered deviations. Two-sided 95%
  bands allow unexpected improvements and control the two-step search jointly.
  One family covers both fixed and matched carry onset at both primary widths.
  A separate primary family covers matched interaction across primary widths.
  Other bands are exploratory within subset, metric, mode and contrast across
  primary widths. Stress stands alone. Within-bin subsets change with width
  and are separate diagnostics. No global claim across these families.
- Require ten contributing wet blocks (dry blocks for dry-only metrics),
  all draws defined and nondegenerate variation. Both classes must qualify for
  a class difference. Otherwise give observations, individual blocks and
  leave-one-block-out sensitivity where defined. Report seed variation apart.
  Onset is the smallest primary width with lower carry bound above zero.
  Positive directional hypotheses are supported above zero, contradicted below
  zero and unresolved otherwise. No equivalence or continuous threshold claims.

## Diagnostics fixed before scoring

- Within each width select wet windows with constant TSL and changing native
  RSL confined to one bin. Preserve complete input history. Pair wet times
  chronologically to nearest unused dry examples satisfying the same conditions
  on that link with identical TSL and coarse bin, breaking ties earlier.
  Retain unmatched wet cases. For the representative trace use 1.2 dB,
  matched wet cases with a dry control and two adjacent valid windows each
  side, nearest to median wet-subset rain rate, then earliest time and lowest
  direction ID. If empty, relax adjacency then dry match, disclosing this.
  Plot seed means only for illustration. Do not select on prediction quality.
- Report the four gauge regimes and additive MSE interaction of Eq. 34.
  Use same-split valid preceding labels. Use the dry baseline, ITU-R P.838-3
  equivalent rates and failure definitions on the physical interpretation pages.
  For each fit and link rank by absolute error or increase in absolute error
  from native, earliest on ties. Show two neighbors each side, including
  missing windows. Signs are diagnostics, not a calibrated wet classifier.
  No change of settings after inspecting test results.
