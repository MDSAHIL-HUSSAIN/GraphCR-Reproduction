# Text edge evidence for GraphCR + V1

This experiment adds one symmetric source-text similarity feature to each retained GraphCR edge. The original resolution algorithm and frozen robust V1 consume the new Random Forest's decisions and probabilities. All arms use the full record population, the same retained edges, and the same 2,000 original oracle answers. The experiment reuses the exact ordered fit rows, including the smaller WDC fit set where initial probes count toward the oracle budget.

| Arm | Input to the matched Random Forest |
|---|---|
| Graph only | Original graph features |
| Character TF-IDF | Original graph features and character 3–5-gram cosine |
| MiniLM | Original graph features and frozen encoder cosine |

The arms reuse the original RF hyperparameters and use the same explicit job seed. The refitted graph-only arm is the paired control and the historical RF and RF + V1 metrics are recorded separately. The original square-root feature sampling policy is preserved, so the integer number of features sampled per split can change at a square boundary. The representation comparison between MiniLM and character TF-IDF holds feature count constant.

Both text arms serialize the same allowlisted source fields and exclude record IDs, source IDs and benchmark entity IDs. The pinned Apache-2.0 MiniLM model is a general-purpose encoder. Its full pretraining corpus cannot be independently audited for benchmark overlap. The CPU backend uses its published AVX2 quantized ONNX export with masked mean pooling, L2 normalization and a 128-token cap. It encodes each distinct text once. The lexical control uses the complete serialized text. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

The extra feature does not expand the retained graph. Cross-component misses remain outside the repair scope. WDC retains the reconstructed input and its upstream supervision and gold-conditioned eligibility caveats.

## Local execution

From the GraphCR-Reproduction project directory:

```powershell
$env:PYTHONHASHSEED = '0'
$py = '.\.venv-local\Scripts\python.exe'
$module = 'research/text_edge_evidence'
& $py -m venv tmp/graphcr-text-encoder
& '.\tmp\graphcr-text-encoder\Scripts\python.exe' -m pip install numpy==1.26.4 onnxruntime==1.20.1 tokenizers==0.21.4
& $py "$module/encoder.py" --models tmp/graphcr-edge-embeddings/model
& $py "$module/test_features.py" -v
& $py "$module/run.py" list
& $py "$module/run.py" run musicbrainz_0.45_31
& $py "$module/run.py" audit musicbrainz_0.45_31
```

Install the encoder and prefetch its checksum-verified assets once before running jobs in parallel. The encoder runtime is isolated from the existing scientific environment. Use `--arm` for a single arm and `--encoder-threads` to limit the encoder's CPU use. The audit requires all three arms and independently counts all six partitions. The experiment saves trained RFs, probabilities, edge cosine scores, original ledger and ordered fit-row hashes, decisions, partitions and scientific provenance. Completed arms are reused after artifact validation.

## Seed-31 development pilots

| Configuration | Graph only + V1 | Character TF-IDF + V1 | MiniLM + V1 |
|---|---:|---:|---:|
| Dexter C0 0.70 | 90.7652% | 90.8062% | 90.9127% |
| Dexter C50 0.70 | 92.3686% | 92.3277% | 92.3359% |
| Dexter C100 0.70 | 92.2990% | 92.2959% | 92.2898% |
| MusicBrainz 0.45 | 82.1628% | 82.3699% | 82.1133% |
| WDC | 98.0400% | 98.0400% | 98.0400% |
| Mean of five configurations | 91.1271% | 91.1680% | 91.1383% |

MiniLM gained 0.0112 percentage points over the matched graph-only control on average and trailed character TF-IDF by 0.0296 pp. Its largest gain was on Dexter C0, with 29 additional false-positive pairs. On MusicBrainz, MiniLM removed 78 false positives and lost 66 true positives relative to the matched graph-only control. Character TF-IDF removed 77 false positives while losing only five true positives.

All 30 partitions passed independent scoring. Each experiment reused its original 2,000-label ledger and made zero new queries. MiniLM's first encoding took approximately 24–66 seconds per pilot at two CPU threads, including runtime initialization. Cached vectors are reusable when the serialized corpus is identical. These five development pilots give no evidence of a material overall transformer gain. Retain graph-only V1 as the default pending stronger evidence.

[Complete pilot metrics and audit receipts](results/pilot_summary.json).
