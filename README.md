# ML-KEM from Scratch

Jupyter notebooks that teach lattice-based post-quantum cryptography by implementing **ML-KEM (Kyber / FIPS 203)** from scratch in Python.

## 📖 Read online (recommended)

The notebooks are easiest to read as a rendered book with navigation, math, and search:

- **English**: https://pqc.hulryung.com/
- **한글**: https://pqc.hulryung.com/ko/

The hosted site auto-renders plots, supports cross-notebook navigation, and switches language via the floating button in the top-right of every page.

## ⚠️ Educational only

This implementation is not constant-time and not side-channel resistant. It passes all 240 of NIST's published ACVP sample vectors for ML-KEM and interoperates with OpenSSL (`tests/test_acvp.py`), but it has had no formal validation or security audit. **Do not use for real encryption.**

## 🧭 Reading order

22 notebooks in five parts. Read in sequence — each notebook builds on the previous one — or start at Part 2 if you know the basics.

**Part 1 — Prerequisites (optional)**

- `notebooks/00a_why_pqc.ipynb` — the quantum threat and where the migration stands
- `notebooks/00b_classical_crypto_recap.ipynb` — RSA, ECDH, KEMs and signatures in ten minutes
- `notebooks/00c_math_toolbox.ipynb` — modular arithmetic, rings, hashes, noise

**Part 2 — Core: building ML-KEM**

1. `notebooks/01_lattice_intro.ipynb` — what is a lattice, why is it hard?
2. `notebooks/02_toy_lwe.ipynb` — the LWE problem on small numbers
3. `notebooks/03_attacking_toy_lwe.ipynb` — break small LWE ourselves
4. `notebooks/04_polynomial_rings.ipynb` — Z_q[x]/(x^n+1) and NTT
5. `notebooks/05_ring_lwe.ipynb` — LWE → Ring-LWE → MLWE
6. `notebooks/06_ml_kem_spec.ipynb` — FIPS 203 implementation walk-through
7. `notebooks/07_ml_kem_tests.ipynb` — NIST test vectors, OpenSSL interop, benchmarks
8. `notebooks/08_hybrid_kem.ipynb` — X25519 + ML-KEM hybrid key exchange
9. `notebooks/09_wrap_up.ipynb` — summary and further reading

**Part 3 — Beyond ML-KEM**

- `notebooks/10_signatures_and_friends.ipynb` — ML-DSA, SLH-DSA, HQC
- `notebooks/11_deployment_and_faq_glossary.ipynb` — deployment status, deadlines, FAQ, glossary

**Part 4 — Quantum Reckoning**

- `notebooks/12_quantum_basics.ipynb` — qubits as vectors
- `notebooks/13_qft_and_period.ipynb` — the quantum Fourier transform
- `notebooks/14_shor_breaks_rsa.ipynb` — Shor's algorithm, running
- `notebooks/15_shor_vs_lattice.ipynb` — why it does not break ML-KEM, and what is still open

**Part 5 — Breaking It for Real**

- `notebooks/16_lll_basis_reduction.ipynb` — LLL
- `notebooks/17_bkz_and_scaling.ipynb` — BKZ
- `notebooks/18_primal_attack_on_lwe.ipynb` — recovering a toy LWE secret
- `notebooks/19_ml_kem_parameters_and_estimator.ipynb` — what attacking real ML-KEM would cost

## 🛠 Run locally

    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    pytest tests/ -v
    jupyter lab notebooks/

## 📚 Build the book locally

    pip install -e ".[book]"
    jupyter-book build .       # English site in _build/html/
    jupyter-book build ko/     # Korean site in ko/_build/html/

## 🚀 Deploy

https://pqc.hulryung.com/ is served by Cloudflare Workers static assets (`wrangler.jsonc`). Every push to `main` is built and deployed by Cloudflare Workers Builds; its build command is set on the `pqc` Worker under Settings → Builds.

To deploy by hand after building both books:

    mkdir -p _build/html/ko && cp -R ko/_build/html/. _build/html/ko/
    npx wrangler@4.177.0 deploy

## 📝 Korean version

한글 버전은 `ko/notebooks/`에 있으며, 코드 셀은 원본과 동일하고 markdown 셀만 번역돼 있습니다. 온라인 책: https://pqc.hulryung.com/ko/

## 📄 License

The code and the book text are released under the [MIT License](LICENSE). The NIST test vectors in `pqc_edu/vectors/` are covered by the [NIST notice](pqc_edu/vectors/README.md#nist-notice) instead.
