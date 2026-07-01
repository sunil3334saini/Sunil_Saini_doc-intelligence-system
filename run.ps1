# Convenience launcher (Windows PowerShell). See README for the manual steps.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1

pip install -q -r requirements.txt
# Recommended for accuracy (comment out to skip the heavier install):
try { pip install -q -r requirements-embeddings.txt } catch { Write-Host "note: local embeddings not installed; using hashing fallback" }

uvicorn backend.main:app --host 0.0.0.0 --port 8000
