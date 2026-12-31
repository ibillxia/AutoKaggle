# ntl-0-796-areebbb-fork-check

- Kaggle kernel: `ibillxia/ntl-0-796-areebbb-fork-check` (private, v2), image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`, machine `NvidiaTeslaT4`.
- Source: areebbb/0-796-six-replies-four-readers (author board-proven 0.796, rank 140 at check time).
- Mechanism: 0.785 base (strong Sinkhorn class balance + equal four readers + paired Kimi review) plus a final writer-model stage: Qwen3-14B-Base NF4 with a class-tagged LoRA adapter reads passages uncertainty-first until 4 minutes before the deadline, checkpoints, then re-applies Sinkhorn balance after any flips.
- Fork deviation (equivalence unproven): the original adapter dataset chelseathng/ntl-clm14-c1 is private/withdrawn and cannot be mounted; v2 mounts the public mirror kaijunlin404/ntl-clm14-c1-by-chelseathng-mirror and changes exactly 3 `wr_dir` owner/slug occurrences in the ipynb to point at the mirror, everything else verbatim. Mirror byte-equivalence with the author's adapter is unproven; downside can fall back to the 0.785 base. v1 (no adapter) was never submitted.
- Status at packaging: submitted ref 60750102, PENDING (expected ~0.796, +0.011 vs team best 0.785, inside the 0.012 noise band). Result to be recorded in a later sync.
- Notebook as pushed (v2): `0-796-six-replies-four-readers.ipynb`, 823150 bytes, md5 `6c3d3e72cbacb9c62b64e445ca4e0373` (author original md5 `c2930fdcf0b7723cf7b7099c61a36e98` before the 3 mirror-path changes), 87 cells / 67 code cells, largest code cell 39034 chars, no embedded archive payload.
- Notebook vendored here verbatim except outputs cleared (831036 bytes; JSON re-serialized, markdown embedded chart image kept).
- Full record: see `../../reports/FORK796_REPORT.md`.
