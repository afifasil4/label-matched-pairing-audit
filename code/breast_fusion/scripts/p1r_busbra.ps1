# BUS-BRA replication (O3) with seed 2026 (Paper1/BUSBRA_PROTOCOL.md). Thin wrapper: all logic, freeze guard,
# environment check, manifest, drift check, validation and fail-closed status live in scripts/busbra_queue.py (its
# tests: scripts/test_busbra_queue.py and scripts/test_busbra_artifacts.py). Exit codes: 0 complete; 1 incomplete (a
# step failed or could not start, an artifact is invalid, the environment was rejected, or an operational error);
# 2 stopped (manifest drift, unreadable or malformed manifest); 3 protocol not frozen.
# Run from breast_fusion/:  powershell -ExecutionPolicy Bypass -File scripts\p1r_busbra.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = if ($env:P1_PYTHON) { $env:P1_PYTHON } else { "python" }  # set P1_PYTHON to the python.exe of the environment
& $py -u scripts/busbra_queue.py
exit $LASTEXITCODE
