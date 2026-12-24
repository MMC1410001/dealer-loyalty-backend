# SonarQube and VAPT — end-to-end guide (Acme Paints backend)

This document describes what was added to the repository and how to run **static analysis (SAST)** with **SonarQube / SonarCloud**, plus **dependency and Python security scans**, and how that fits into a **VAPT** (vulnerability assessment and penetration testing) programme.

SonarQube is **not** a full penetration test. Use it for **continuous code quality + security hotspots + bugs**. Combine it with **pip-audit** (CVEs), **Bandit** (Python SAST), **secret scanning**, and **DAST** (e.g. OWASP ZAP against a running API) for a stronger VAPT evidence pack.

---

## 1. What was added in this repo

| Item | Purpose |
|------|---------|
| `sonar-project.properties` | SonarScanner project settings (sources, exclusions, coverage path). |
| `.github/workflows/sonarqube.yml` | CI: install deps, `pytest` + `coverage.xml`, run Sonar scan. |
| `.github/workflows/security-sast.yml` | CI: `pip-audit` + `bandit`, weekly schedule, upload `reports/` artifacts. |
| `requirements-dev.txt` | `pytest-cov`, `bandit`, `pip-audit` for local/CI use. |
| `pyproject.toml` | `[tool.coverage.*]` and `[tool.bandit]` for consistent local + CI behaviour. |
| `ci/run_security_checks.ps1` / `ci/run_security_checks.sh` | One-shot local checks before pushing. |
| `.gitignore` | `.scannerwork/`, `reports/` so scanner and local reports are not committed. |

---

## 2. Choose SonarCloud vs self-hosted SonarQube

### Option A — SonarCloud (fastest)

1. Sign in at [https://api.example.com](https://api.example.com) and import this GitHub repository (or create a project manually).
2. Note the **organization key** and set it in `sonar-project.properties`:

   ```properties
   sonar.organization=your-sonarcloud-org-key
   ```

3. Align **`sonar.projectKey`** with the key SonarCloud shows for the project (edit `sonar-project.properties` if SonarCloud generated a different key).
4. Create a **Sonar token** (User → My Account → Security) or use the token SonarCloud shows after onboarding.
5. In GitHub: **Settings → Secrets and variables → Actions**, add:

   - `SONAR_TOKEN` — required.

   Do **not** set `SONAR_HOST_URL` for SonarCloud (the action uses SonarCloud’s host by default when the URL secret is empty).

### Option B — Self-hosted SonarQube

1. Install SonarQube (Docker or Linux package) per [official docs](https://api.example.com/sonarqube/latest/setup/install-server/).
2. Create a project in the UI; set **`sonar.projectKey`** in `sonar-project.properties` to match.
3. Create a **user token** in SonarQube.
4. GitHub secrets:

   - `SONAR_TOKEN` — required.
   - `SONAR_HOST_URL` — required (e.g. `https://api.example.com`).

---

## 3. GitHub Actions setup (CI)

1. Push the new files to a branch that matches the workflow triggers (`main`, `master`, `develop`, or `dev-merge`), or edit `on:` in both YAML files to match your default branch names.
2. Add secrets as in section 2.
3. Open **Actions** and run **SonarQube** and **Security SAST** workflows (or open a PR to trigger them).

**Sonar workflow expectations**

- Installs `backend/requirements.txt` + `requirements-dev.txt`.
- Runs `pytest backend/tests` with `coverage.xml` at repo root (matches `sonar.python.coverage.reportPaths`).

If tests fail in CI because of missing API keys or data, fix test isolation (env mocks) or use a **dedicated CI env** with non-production secrets. Sonar still benefits from a **green** test run + coverage.

---

## 4. Local run (developer machine)

From the **repository root**:

```powershell
pip install -r backend/requirements.txt -r requirements-dev.txt
$env:PYTHONPATH = "."
pytest backend/tests --cov=backend --cov-report=xml:coverage.xml --cov-report=term-missing
```

Or use the bundled script (PowerShell on Windows):

```powershell
powershell -ExecutionPolicy Bypass -File ci/run_security_checks.ps1
```

On Linux/macOS:

```bash
chmod +x ci/run_security_checks.sh
./ci/run_security_checks.sh
```

### Install SonarScanner CLI (local Sonar upload)

1. Download [SonarScanner](https://api.example.com/sonarqube/latest/analyzing-source-code/scanner-cli/installing-the-sonarscanner-cli/) and add it to `PATH`.
2. From repo root (after `coverage.xml` exists):

   ```bash
   # SonarCloud example
   sonar-scanner -Dsonar.host.url=https://api.example.com -Dsonar.login=$SONAR_TOKEN

   # Self-hosted example
   sonar-scanner -Dsonar.host.url=https://sonar.example.com -Dsonar.login=$SONAR_TOKEN
   ```

Do not commit tokens. Use env vars or your shell profile locally; use GitHub Secrets in CI.

---

## 5. VAPT-oriented checklist (beyond Sonar)

Use this as an evidence checklist for assessors.

| Layer | Tool / activity | Notes |
|--------|-----------------|--------|
| SAST (code) | SonarQube / SonarCloud | Bugs, hotspots, coverage; fix or **review + waive** with comment. |
| Python SAST | Bandit (`security-sast.yml`, `ci/*`) | Tune `pyproject.toml` `[tool.bandit]` if needed. |
| Dependencies | pip-audit | Upgrade or pin transitive fixes; document accepted risks. |
| Secrets | GitHub secret scanning, `git-secrets`, TruffleHog | Ensure `.env` never committed (already in `.gitignore`). |
| DAST (running API) | OWASP ZAP / Burp | Point at **staging**; include auth if your API uses tokens. |
| TLS / headers | SSL Labs, securityheaders.com | For public ingress only. |
| Infra / container | Trivy/Snyk on image, CIS benchmarks | If you deploy with Docker/Kubernetes. |
| Voice / file upload | Manual + automated abuse cases | Size limits, content types, authz (already relevant for `/voice` routes). |

---

## 6. Tuning Sonar exclusions

Edit `sonar-project.properties` if:

- You add large generated trees under `backend/` (exclude them).
- Coverage should ignore specific packages (use `sonar.coverage.exclusions`).

Keep **`.env` and credentials** out of analysis and out of git; `sonar.exclusions` already skips common data and credential paths.

---

## 7. Troubleshooting

| Symptom | What to check |
|---------|----------------|
| SonarCloud “organization required” | Uncomment and set `sonar.organization` in `sonar-project.properties`. |
| “Project not found” | `sonar.projectKey` must match the SonarCloud/SonarQube project key. |
| No coverage in Sonar | `coverage.xml` must exist **before** `sonar-scanner`; path must match `sonar.python.coverage.reportPaths`. |
| pip-audit fails CI | Upgrade deps when fixes exist; otherwise document in `audit/accepted-vulnerabilities.md` and pass `--ignore-vuln` in `security-sast.yml` (e.g. **PYSEC-2025-183** on PyJWT 2.12.1 — disputed, no newer PyPI release). |
| bandit fails CI | Review findings; fix code or add narrow `# nosec` with justification (use sparingly). |

---

## 8. Branch names

Workflows trigger on `main`, `master`, `develop`, and `dev-merge`. If your team uses different names, edit `.github/workflows/sonarqube.yml` and `.github/workflows/security-sast.yml` under `on:` → `branches:`.
