# ntl-0-764-omer-fork-check

- Kaggle kernel: `ibillxia/ntl-0-764-omer-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: omerfarukmerey 0.764 Bi-Cluster Readers from Public Weights.
- Mechanism: new bi-cluster readers bicl_phi4 (w0.1184) + bicl_q14 (w0.154); zero-change fork, ref 60283468.
- Notebook as pushed: `0-764-bi-cluster-readers-from-public-weights.ipynb`, 945620 bytes, md5 `1eb5bbfd3319239ae023fbcb694d5c2e`, 57 cells / 50 code cells, largest code cell 481560 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
