# Changelog

All notable changes are kept in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## 1.1.0 — 2027-01-01

### Fixed: ML-KEM did not match final FIPS 203

Keys and ciphertexts made by 1.0.0 worked with 1.0.0 but not reliably with other implementations. Both bugs were found by running NIST's ACVP vectors.

- `K-PKE.KeyGen` now hashes `G(d || k)`. Before, it hashed `G(d)` as in the 2023 draft, so a given seed produced different keys from every other FIPS 203 implementation.
- `SampleNTT` no longer repeats coefficients when 504 bytes of SHAKE-128 are not enough. This affected about 3%, 7% and 13% of ML-KEM-512, 768 and 1024 keys. A key pair from 1.0.0 that was affected will not decapsulate correctly with 1.1.0.

### Added

- All 240 of NIST's ACVP sample vectors for ML-KEM (`pqc_edu/vectors/`, `tests/test_acvp.py`), and interoperability tests against the `cryptography` package
- The input checks of FIPS 203 §7.2 and §7.3: encaps and decaps raise `ValueError` on malformed input
- Notebook 07: test vectors, the story of both bugs, and a conversation with OpenSSL
- Notebook 08: the exact `X25519MLKEM768` byte layout from RFC 10024
- Notebook 10: a working ML-DSA signature
- Notebook 15: the November 2026 quantum algorithm for module lattices

### Changed

- Deployment status, standards and NIST deadlines brought up to January 2027 (notebooks 00a, 08–11)
- Notebook 19: attack costs recomputed with the lattice estimator, and no longer confused with NIST's AES targets
- Notebook 14: 21 and 35 are now really factored through the period, not by a lucky gcd
- Corrections: who sends the KEM key in TLS 1.3 (00b), the direction of Regev's reduction (01), 17^11 (03), why ML-KEM's NTT has 7 layers (04), decryption failure rates (06), the LLL bound (16)
- Landing pages and README describe all 22 notebooks in five parts
- LLL recomputes only the Gram-Schmidt rows it needs: same output, more than twice as fast, so notebook 18 and the book build faster
- Requires `cryptography>=48`

## [1.0.0] — 2026-04-26

First stable release. The 5-part curriculum (prerequisites, core ML-KEM build, beyond ML-KEM, Quantum Reckoning, lattice attacks) is complete in both English and Korean.

### Highlights

- **Part 1**: optional primers — why PQC, classical-crypto recap, math toolbox
- **Part 2**: core path — toy LWE → ring LWE → ML-KEM (FIPS 203 spec + tests) → hybrid KEM
- **Part 3**: signatures (ML-DSA / SLH-DSA), deployment + FAQ glossary
- **Part 4**: Quantum Reckoning — quantum basics, QFT/period finding, Shor breaks RSA, why lattices resist Shor
- **Part 5**: practical attacks — LLL basis reduction, BKZ, primal attack on LWE, parameter estimation
- **Capstone**: links to [pq-messenger](https://pqmsg.hulryung.com/) — a Signal-style PQ messenger built on this `pqc_edu` library
- Full Korean translation served at `/ko/`

### Site / Infra

- Canonical site moved to **`pqc.hulryung.com`** (Vercel-hosted)
- Legacy `hulryung.github.io/ml-kem-notebooks/*` URLs redirect path-aware to the new domain
- CI deploys to Vercel on every push to `main`
- `actions/cache` for `.jupyter_cache` so doc-only pushes skip notebook re-execution
- hreflang + JSON-LD TechArticle structured data on every page

[1.0.0]: https://github.com/hulryung/ml-kem-notebooks/releases/tag/v1.0.0
