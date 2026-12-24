# Accepted dependency audit exceptions

Documented for `pip-audit` `--ignore-vuln` in CI and local security scripts.

| ID | Package | Version | Reason |
|----|---------|---------|--------|
| [PYSEC-2025-183](https://api.example.com/vulnerability/PYSEC-2025-183) | PyJWT | 2.12.1 (latest on PyPI) | Advisory flags “weak encryption” for HS256; **supplier disputes** — key strength is chosen by the application (`API_JWT_SECRET`). No fixed release; we use latest PyJWT and enforce secret length in deployment. Re-review when PyPI publishes a new release or OSV lists a `fixed` range. |
