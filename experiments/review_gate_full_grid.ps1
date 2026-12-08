# Full reproducibility runner for experimental C4 GRL matrix on corrected candidate scene protocol.
# Run from Monster PowerShell, as the owner chooses; this script is NOT a claim of completed results.
# It will rerun existing completed folds only if the validation artifacts are missing.
$ErrorActionPreference = 'Stop'
$Scripts = $PSScriptRoot
$P = Split-Path -Parent $Scripts
$Python = Join-Path $P '.venv\Scripts\python.exe'
$LogRoot = Join-Path $P 'results\d3ai_scene_gate_04dec\full_grid_logs'
New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
$Seeds = @(42,43,44)
$Lambdas = @(0.0,0.1,0.3,1.0)
$Folds = @(0,1,2,3,4,5)
& $Python (Join-Path $Scripts 'review_gate_tests.py')
if ($LASTEXITCODE -ne 0) { throw 'Integrity tests failed; refusing model run.' }
foreach ($s in $Seeds) {
 foreach ($lam in $Lambdas) {
  $id = ('s{0}_lam{1}' -f $s, ([string]$lam).Replace('.','p'))
  $log = Join-Path $LogRoot ($id + '.log')
  Write-Host ('TRAIN ' + $id)
  & $Python (Join-Path $Scripts 'review_gate_nested_train.py') --seed $s --lam $lam --outer-fold 0 1 2 3 4 5 2>&1 | Tee-Object -FilePath $log
  if ($LASTEXITCODE -ne 0) { throw ('Train failed: '+$id) }
  & $Python (Join-Path $Scripts 'review_gate_nested_integrity.py')
  if ($LASTEXITCODE -ne 0) { throw ('Nested isolation audit failed: '+$id) }
  & $Python (Join-Path $Scripts 'review_gate_nested_aggregate.py') --lam $lam --seed $s
  if ($LASTEXITCODE -ne 0) { throw ('Incomplete CV: '+$id) }
  & $Python (Join-Path $Scripts 'review_gate_nested_attack.py') --lam $lam --seed $s --attacker res_mlp_strong --surface oracle
  if ($LASTEXITCODE -ne 0) { throw ('Strong independent attack failed: '+$id) }
 }
}
Write-Host 'Full scene-candidate nested matrix successfully finished; still not participant-independent.'

# Matched post-encoder perturbations on the trained unprotected C4; 1 and 16 queries.
& $Python (Join-Path $Scripts 'review_gate_nested_perturbations.py') --control all --queries 1 16
if ($LASTEXITCODE -ne 0) { throw 'Perturbation robustness did not complete.' }
& $Python (Join-Path $Scripts 'review_gate_privacy_utility.py') --strict --bootstrap 1000
if ($LASTEXITCODE -ne 0) { throw 'Strict matched privacy-utility curve did not complete.' }
& $Python (Join-Path $Scripts 'review_gate_grl_gradient_test.py')
if ($LASTEXITCODE -ne 0) { throw 'GRL gradient unit tests failed.' }
& $Python (Join-Path $Scripts 'review_gate_claim_tiers.py')
& $Python (Join-Path $Scripts 'review_gate_submission_gate.py')
& $Python (Join-Path $Scripts 'review_gate_provenance.py')
& $Python (Join-Path $Scripts 'review_gate_package.py')
Write-Host 'Artifact and strict evidence gate audit complete.'
