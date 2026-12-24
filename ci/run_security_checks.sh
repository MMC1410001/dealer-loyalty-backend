#!/usr/bin/env bash
# Local security checks (VAPT prep). Run from repository root:
#   chmod +x ci/run_security_checks.sh && ./ci/run_security_checks.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p reports

echo "== pip-audit (CVEs in backend/requirements.txt) =="
python -m pip install -q pip-audit
# PYSEC-2025-183: disputed PyJWT HS256 advisory; see audit/accepted-vulnerabilities.md
IGNORE=(--ignore-vuln PYSEC-2025-183)
python -m pip_audit -r backend/requirements.txt -r requirements-dev.txt --desc "${IGNORE[@]}"
python -m pip_audit -r backend/requirements.txt -r requirements-dev.txt --format=json -o reports/pip-audit.json "${IGNORE[@]}"

echo "== bandit (Python SAST) =="
python -m pip install -q "bandit[toml]"
python -m bandit -c pyproject.toml -r backend -f json -o reports/bandit-report.json
python -m bandit -c pyproject.toml -r backend -f txt -o reports/bandit-report.txt

echo "== pytest + coverage (scoped gate, matches Sonar workflow) =="
python -m pip install -q pytest pytest-cov
export PYTHONPATH="."
pytest backend/tests \
  --cov=backend.security \
  --cov=backend.models \
  --cov=backend.middleware.api_jwt \
  --cov=backend.app.router_lexicon \
  --cov=backend.app.memory \
  --cov=backend.src.util.regex_safe \
  --cov-report=xml:coverage.xml \
  --cov-report=term-missing \
  --cov-fail-under=80 \
  -q --tb=short

echo "Done. Reports under reports/ and coverage.xml at repo root."
