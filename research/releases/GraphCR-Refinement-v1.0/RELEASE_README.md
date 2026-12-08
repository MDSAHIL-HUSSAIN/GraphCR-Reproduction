# GraphCR-anchored probabilistic partition refinement Version 1.0

This release preserves the exact tested implementation and configuration, the
13 development runs at seed 31, and the 39 fresh confirmation runs at seeds
41, 59 and 71. The version name applies to the archive. The internal
development-era config version string and source bytes were preserved so that
all recorded hashes still resolve to the tested files.

All 39 confirmation bundles include their original trained classifier,
learning checkpoint, ordered graph features and predictions, oracle trace,
candidate banks, simulated truth indices, scored candidates, final clusters,
and audit. Seed 31 retains its original memberships, queried labels, decision
logs, metrics, and execution logs. No saved seed-31 classifiers or complete
learning intermediates existed to include.

See research/reports/COMPLETE_SCIENTIFIC_VALIDATION.md for development and
research/confirmation_runs/confirmation_analysis.md for confirmation. WDC is a
fixed-input reconstruction with 1,000 upstream training labels plus the shared
2,000 unique downstream label cap.

RELEASE_MANIFEST.json records SHA-256 per file, all paired-job locations,
frozen scientific source and configuration hashes, and installed package
versions. Verify the external archive digest before extracting. Run Python
3.10 in a matching Windows environment to consume trusted archived joblib
files. The archive contains the inputs and Python dependency records without
bundling an installed virtual environment.
