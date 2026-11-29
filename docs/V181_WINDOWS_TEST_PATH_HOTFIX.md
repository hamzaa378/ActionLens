# ActionLens v0.18.1 Windows path-regression hotfix

## Trigger
`RUN_102_VERIFY_V180_SOURCE_FRESH_WINDOWS_CMD.cmd` on native Windows failed `test_33_candidate_paths_not_base_checkpoint` because a test matched the literal POSIX substring `weights/actionlens_v180` against a valid Windows native `Path` string (`...\weights\actionlens_v180\...`). All other reported source tests passed. **No TSM model fitting or development evaluation took place.**

## Code and scope
Only the test assertion is fixed using `candidate.relative_to(root).parts[:2] == ('weights','actionlens_v180')`. The test also confirms the candidate suffix is `.pt`, and another regression checks Windows-style `PureWindowsPath`. The `src/actionlens/` Python files are byte-identical to v0.18.0. Existing RUN_102 is left intact; RUN_109 performs the v0.18 targeted test then the entire RUN_102 regression suite. No model, media, report or checkpoint file is shipped in this source ZIP.

## Fresh PowerShell
Download the new v0.18.1 ZIP into Downloads, extract, install in the permanent ActionLens folder, then execute:

```powershell
$ErrorActionPreference='Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_109_VERIFY_V181_WINDOWS_HOTFIX_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {throw 'Hotfix regression verification failed'}
& .\RUN_103_TRAIN_ONLY_ERROR_ATLAS_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {throw 'Atlas failed'}
& .\RUN_104_FREEZE_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {throw 'Plan failed'}
& .\RUN_105_AUDIT_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {throw 'Plan audit failed'}
```

These commands do not fit a model. Separate RUN_106 CUDA training requires explicit `FIT` approval; RUN_107 requires explicit `DEV`. Native GPU fitting and accuracy effects remain unverified.
