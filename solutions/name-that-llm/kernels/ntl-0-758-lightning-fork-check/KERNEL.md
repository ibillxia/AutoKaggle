# ntl-0-758-lightning-fork-check

- Kaggle kernel: `ibillxia/ntl-0-758-lightning-fork-check` (private), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: lightningv08/0-758-qwen3-8-27b-kimi-atlas-flash-pairs.
- Mechanism: PROBE_WEIGHT 0.10->0.07 + embedded flash-pair archive; zero-change fork, ref 60261295.
- Notebook as pushed: `0-758-qwen3-8-27b-kimi-atlas-flash-pairs.ipynb`, 908316 bytes, md5 `f00be1651e96d96f42b142021a05ba97`, 50 cells / 47 code cells, largest code cell 481554 chars.
- The notebook itself is **not** vendored in this repo: several generations embed a ~450-516KB base64 archive cell (flash-pair / pipeline payload), so only `kernel-metadata.json` (mounts, image, sources) and this note are synced. The exact bytes are identified by the md5 above and live in the Kaggle kernel / source notebook; zero-change forks are byte-identical to their source except where the report states otherwise.
- Full record: see the matching report in `../../reports/`.
