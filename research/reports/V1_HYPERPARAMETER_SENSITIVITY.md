# V1 hyperparameter sensitivity

Independently rescored 156/156 frozen-input trials. These are prespecified stress tests on seeds 41, 59 and 71 with no additional oracle queries.

| Variant | n | Mean F1 | Precision | Recall | Worst F1 change (pp) | Median refinement (s) |
|---|---:|---:|---:|---:|---:|---:|
| exact_limit_low | 39 | 91.0598% | 98.0065% | 85.2533% | -0.0607 | 1.502 |
| exact_limit_high | 39 | 91.0402% | 98.0192% | 85.2077% | -0.4842 | 7.546 |
| model_strength_low | 39 | 91.0514% | 98.0573% | 85.1986% | -0.3258 | 8.245 |
| model_strength_high | 39 | 91.0616% | 98.0145% | 85.2501% | -0.1639 | 7.433 |

Configurations share corpora. Frozen V1 settings were not updated.
WDC uses a reconstructed graph with upstream supervision and gold-conditioned eligibility.
