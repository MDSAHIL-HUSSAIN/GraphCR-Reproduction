# Reproducibility

Use the project environment from [requirements-local-original.txt](requirements-local-original.txt) on Windows or [cloud-requirements.lock.txt](environment/cloud-requirements.lock.txt) on Linux. The corresponding environment reports live under [environment](environment). Verify any separate experiment environment against its protocol first.

Frozen V1 source and configuration hashes are in the [release manifest](research/releases/GraphCR-Refinement-v1.0/RELEASE_MANIFEST.json). The full archive SHA-256 is `ec5362666d1468a5712c06bc33d76228273ea3850278b7e9c00cbc8bf6661505`. On the preserved workspace, run:

```powershell
Get-FileHash 'research/releases/GraphCR-Refinement-v1.0/GraphCR-Refinement-v1.0.zip' -Algorithm SHA256
```

External artifact paths are relative to the retained project root. For an exact transfer, copy the listed path from that workspace to the same relative path under the checkout and verify SHA-256 and bytes against the manifest. Identical content is identified by the same `sha256:` ID. Existing retained files remain the primary store for assets with unknown redistribution rights or oversized binary payloads. Access to that disk or an authorized copy is required for such artifacts. GitHub access alone cannot retrieve them.

Upstream GraphCR source is [vicolinho/graphCR](https://github.com/vicolinho/graphCR), pinned at `68c0df6c774b2ff08edc9ae2491301deb00cc583`. To obtain the pristine source from the authors, use:

```powershell
git clone https://github.com/vicolinho/graphCR.git original_source/graphCR
git -C original_source/graphCR checkout --detach 68c0df6c774b2ff08edc9ae2491301deb00cc583
```

The exact instrumented vendor tree must come from the retained workspace or another authorized copy. Its content hashes are indexed individually for verification. FAMER is Apache-2.0 and pinned at `0e7013ca52f04b10e8732aaf644397b1fb832519` in [FAMER_Clustering](https://github.com/dbs-leipzig/FAMER_Clustering). The author-hosted paper is CC BY 4.0. Dataset permissions and source links are recorded separately in the [dataset manifest](DATASET_MANIFEST.json).

The original reproduction audit distinguishes unresolved unpublished feature definitions, CLIP integration and MSCD. For paired V1 comparisons, keep graph identities, fitted graph features, oracle ledgers, seed, candidate search and scorer provenance. Compare paired local results separately from digitized paper values.
