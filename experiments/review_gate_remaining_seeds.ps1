# Complete prespecified second and third training seeds; frozen C4, 4 lambda, 6 outer folds.
# This command is intentionally separate from the first-seed experiment to preserve the original checkpoints.
$ErrorActionPreference = 'Continue' # Python emits benign nonwritable-NumPy UserWarning to stderr; explicit process exit-code gates remain enforced.
$Scripts = $PSScriptRoot
$P = Split-Path -Parent $Scripts
$Python = Join-Path $P '.venv\Scripts\python.exe'
$Out = Join-Path $P 'results\d3ai_scene_gate_04dec'
$Logs = Join-Path $Out 'seed_replication_logs'
New-Item -Path $Logs -ItemType Directory -Force | Out-Null
& $Python (Join-Path $Scripts 'review_gate_tests.py')
if ($LASTEXITCODE -ne 0) { throw 'DATA_GATE_FAILED' }
& $Python (Join-Path $Scripts 'review_gate_grl_gradient_test.py')
if ($LASTEXITCODE -ne 0) { throw 'GRADIENT_GATE_FAILED' }
foreach ($s in @(43,44)) {
 foreach ($lam in @(0.0,0.1,0.3,1.0)) {
  $tag=('NESTED_C4_lam{0}_s{1}' -f ([float]$lam).ToString('0.0',[System.Globalization.CultureInfo]::InvariantCulture).Replace('.','p'),$s)
  $complete=Join-Path $Out ($tag+'_sixfold_nested_summary.json')
  $attacked=Join-Path $Out ($tag+'_nested_strong_attack.json')
  if (-not (Test-Path $complete)) {
   Write-Host 'TRAINING' $tag
   & $Python (Join-Path $Scripts 'review_gate_nested_train.py') --lam $lam --seed $s --outer-fold 0 1 2 3 4 5 2>&1 | Tee-Object -FilePath (Join-Path $Logs ($tag+'_train.log'))
   if ($LASTEXITCODE -ne 0) {throw ('TRAIN_FAILED '+$tag)}
   & $Python (Join-Path $Scripts 'review_gate_nested_integrity.py')
   if ($LASTEXITCODE -ne 0) {throw ('INNER_OUTER_GUARD_FAILED '+$tag)}
   & $Python (Join-Path $Scripts 'review_gate_nested_aggregate.py') --lam $lam --seed $s
   if ($LASTEXITCODE -ne 0) {throw ('AGGREGATE_FAILED '+$tag)}
  }
  if (-not (Test-Path $attacked)) {
   Write-Host 'INDEPENDENT ATTACK' $tag
   & $Python (Join-Path $Scripts 'review_gate_nested_attack.py') --lam $lam --seed $s --attacker res_mlp_strong --surface oracle 2>&1 | Tee-Object -FilePath (Join-Path $Logs ($tag+'_attacker.log'))
   if ($LASTEXITCODE -ne 0) {throw ('ATTACK_FAILED '+$tag)}
  }
  Write-Host 'VERIFIED' $tag
 }
}
& $Python (Join-Path $Scripts 'review_gate_privacy_utility.py') --strict --bootstrap 1000
if ($LASTEXITCODE -ne 0) {throw 'PRIVACY_UTILITY_FINAL_FAILED'}
& $Python (Join-Path $Scripts 'review_gate_claim_tiers.py')
& $Python (Join-Path $Scripts 'review_gate_dossier.py')
& $Python (Join-Path $Scripts 'review_gate_provenance.py')
Write-Host 'REPLICATED_C4_GRL_GRID_COMPLETE'