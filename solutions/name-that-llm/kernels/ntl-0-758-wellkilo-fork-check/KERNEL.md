# ntl-0-758-wellkilo-fork-check

- Kaggle kernel: `ibillxia/ntl-0-758-wellkilo-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`, machine `NvidiaTeslaT4`.
- Source: wellkilo [LB 0.757] Kimi 0.08 + ATLAS.
- Mechanism: Kimi PROBE_WEIGHT 0.10->0.08, cross-review 0.30->0.32, no flash gate; zero-change fork (enable_internet=false), ref 60236279.
- Notebook as pushed: `lb-0-757-name-that-llm-kimi-0-08-atlas.ipynb`, 417657 bytes, md5 `ca5fa6fc893facead9d8cc00b230cf5e`, 41 cells / 35 code cells, largest code cell 70355 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
