# Impact GraphCR failure analysis

## MusicBrainz at 0.35

The final F1 of 0.0385 reflects precision of 0.0197 and recall of 0.8180. Validation found 661,036 false-positive pairs and 2,957 false negatives. One output cluster alone contained 1,118 records, 954 true-positive pairs, and **623,449 false-positive pairs**, approximately 94% of all FPs for this graph.

The starting source-top partition already contained a 1,160-record cluster. Repair reduced the graph's false positives from 729,624 to 661,036 and increased F1 from 0.0351 to 0.0385. The underlying over-merge was present before the search and mostly persisted. The component-local recall ceiling is 0.8219, close to the observed recall, so additional recall within current component boundaries could contribute little here. Meaningful improvement requires separating entities inside the oversized block while preserving its true pairs.

The run spent 1,394 labels on unobserved pairs. Its global missing-pair prior was 0.00249 and its initial merge boundary was 0.01854. A constant missing-edge prior, the restricted split candidates, the acceptance rule, and the fixed sweep limit are plausible contributors. The saved artifacts do not show which alternative multiway splits would have been available or selected under a different proposal rule. They cannot attribute the failure to a single stage.

## Dexter at lower thresholds

Dexter C100 at 0.30 and 0.50 trailed the published reference by 0.1407 and 0.1264. At 0.30, Impact GraphCR achieved 0.6870 precision and 0.8739 recall with 6,377 false positives and 2,019 false negatives. At 0.70, precision rose to 0.8904 and recall fell to 0.8374. The precision change is consistent with low-threshold mixing. These are different input graphs, so the comparison does not establish a controlled effect of the repair rule.

## WDC

Impact GraphCR and the original input returned identical membership sets across all 1,801 components, including isolated records. Impact GraphCR yielded 7,762 TP, 383 FP and 41 FN. The existing matched GraphCR reproduction yielded 7,491 TP, 10 FP and 312 FN. Impact retained more true relationships and also retained more incorrect ones. Its micro-F1 was lower by 0.00555.
