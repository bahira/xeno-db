# Security Policy

## Supported Versions

Only the latest release / `main` branch of `bahira/xeno-db` receives security fixes.

## Threat Model & Guarantees

- **Untrusted on-disk containers**:
  - `.xenodb` v2 (`suite/xenodb.c`): `xdb_validate_file()` validates magic (`XDB2`), version, tile dimensions, header/directory/tile CRC32C, non-overflowing offsets/lengths, exception indices, and `NaN`/infinite summary flags before reading payload data. Writes use sibling `mkstemp` + `fsync` + atomic `rename` + parent-directory `fsync` so concurrent `mmap` readers cannot observe torn files or hit `SIGBUS`.
  - `.platodb` v1 (`suite/plato_db.h`): `plato_db_validate_mapped()` verifies magic (`PLATODB1`), version, dimension/tile geometry, 64-byte-aligned `traces_offset`, exact file size, `mul_overflow` guards, header CRC32C, payload CRC32C, and per-tile CRC32C on `mmap` open. Writes use a persistent `<path>.lock` sidecar with `flock(LOCK_EX)` plus sibling `mkstemp` + `fsync` + atomic `rename` + parent-directory `fsync`.
  - `.platodb` WAL (`suite/plato_db.h`): append-only CRC32C-framed records (`PLW1`) with monotonic `seq` tracking (`hdr.wal_seq`) for idempotent crash recovery. Recovery stops cleanly at the first truncated or corrupted record and never applies unverified bytes.
- **Integrity vs. confidentiality**: CRC32C detects accidental corruption and torn writes; CRC32C is **not** cryptographic authentication against an active adversary. Wrap persisted stores with an external MAC/signature (e.g., Ed25519 / HMAC-SHA256) when integrity against tampering is required.
- **CI hardening**: `test_topk_omega.c`, `test_plato_db.c`, `test_plato_quad_mmr.c`, `test_plato_db_persist.c`, `test_db.c`, and `test_xenodb_corrupt.c` run under `-Wall -Wextra -Werror -fsanitize=address,undefined` on Linux x86_64 and ARM64.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (`Security -> Advisories -> Report a vulnerability`) in [`bahira/xeno-db`](https://github.com/bahira/xeno-db/security/advisories) with a minimal reproducing input, compiler flags, and expected vs. observed behavior. Do not post exploit payloads in public issues before triage.
