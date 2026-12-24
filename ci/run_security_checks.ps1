# Local / agent security checks (VAPT prep). Run from repository root:
#   powershell -ExecutionPolicy Bypass -File ci/run_security_checks.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "reports" | Out-Null

Write-Host "== pip-audit (CVEs in backend/requirements.txt) ==" -ForegroundColor Cyan
python -m pip install -q pip-audit
# PYSEC-2025-183: disputed PyJWT HS256 advisory; see audit/accepted-vulnerabilities.md
$ignore = @("--ignore-vuln", "PYSEC-2025-183")
python -m pip_audit -r backend/requirements.txt -r requirements-dev.txt --desc @ignore
python -m pip_audit -r backend/requirements.txt -r requirements-dev.txt --format=json -o reports/pip-audit.json @ignore

Write-Host "== bandit (Python SAST) ==" -ForegroundColor Cyan
python -m pip install -q "bandit[toml]"
python -m bandit -c pyproject.toml -r backend -f json -o reports/bandit-report.json
python -m bandit -c pyproject.toml -r backend -f txt -o reports/bandit-report.txt

Write-Host "== pytest + coverage (scoped gate, matches Sonar workflow) ==" -ForegroundColor Cyan
python -m pip install -q pytest pytest-cov
$env:PYTHONPATH = "."
pytest backend/tests `
  --cov=backend.security `
  --cov=backend.models `
  --cov=backend.middleware.api_jwt `
  --cov=backend.app.router_lexicon `
  --cov=backend.app.memory `
  --cov=backend.src.util.regex_safe `
  --cov-report=xml:coverage.xml `
  --cov-report=term-missing `
  --cov-fail-under=80 `
  -q --tb=short

Write-Host "Done. Reports under .\reports\ and coverage.xml at repo root." -ForegroundColor Green
