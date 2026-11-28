<#
Publishes the bot's latest state to the public site: exports live.json
(derived output only, see scripts/export_web_data.py --live), validates it
and pushes it to the `site-data` branch. A workflow on that branch then asks
.github/workflows/web.yml to rebuild the site.

Runs after the bot (scripts/install_task_scheduler.ps1 -Publish), or by hand:

    powershell -ExecutionPolicy Bypass -File scripts\publish_site_data.ps1            # export, commit, push
    powershell -ExecutionPolicy Bypass -File scripts\publish_site_data.ps1 -NoPush    # export and commit only

The branch lives in a separate worktree (.site-data/, git-ignored), so the
main checkout is never touched. Pushing uses this machine's git credentials.
Log: live\logs\publish_<date>.log
#>
param(
    [string]$Branch = "site-data",
    [string]$Remote = "origin",
    [string]$Config = "config_live_us.yaml",
    [switch]$NoPush
)

$ErrorActionPreference = "Continue"

# Alpaca Support (2026-11-28): under the Basic plan even derived output may not
# be shown to third parties without advance written approval. The site-data
# branch is in a public repository, so pushing it would publish the bot's state.
if (-not $NoPush) {
    Write-Host "Publishing is disabled: Alpaca does not allow public display of the bot's state. Use -NoPush for a local export."
    exit 1
}
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$exporter = Join-Path $repo "scripts\export_web_data.py"
$worktree = Join-Path $repo ".site-data"
$logDir = Join-Path $repo "live\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("publish_" + (Get-Date -Format "yyyyMMdd") + ".log")

function Write-Log([string]$text) {
    $line = (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + "  " + $text
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Step([string]$what, [scriptblock]$command) {
    $output = & $command 2>&1 | Out-String
    if ($output.Trim()) { Write-Log $output.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

try {
    Write-Log "Publishing live data to $Remote/$Branch"

    if (-not (Test-Path (Join-Path $worktree ".git"))) {
        git -C $repo fetch $Remote $Branch 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Invoke-Step "worktree add" { git -C $repo worktree add -B $Branch $worktree "$Remote/$Branch" }
        } else {
            Write-Log "Branch $Branch does not exist yet: creating it as an orphan branch"
            Invoke-Step "worktree add --orphan" { git -C $repo worktree add --orphan -b $Branch $worktree }
        }
    } else {
        git -C $worktree pull --ff-only $Remote $Branch 2>&1 | Out-Null
    }

    $workflowDir = Join-Path $worktree ".github\workflows"
    New-Item -ItemType Directory -Force $workflowDir | Out-Null
    Copy-Item (Join-Path $repo "scripts\site-data\dispatch.yml") (Join-Path $workflowDir "site-data.yml") -Force

    Invoke-Step "export" { & $python $exporter --live --live-config $Config --out $worktree }
    Invoke-Step "check" { & $python $exporter --check (Join-Path $worktree "live.json") }

    Invoke-Step "git add" { git -C $worktree add live.json .github }
    git -C $worktree diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Log "No changes since the last export"
    } else {
        $stamp = Get-Date -Format "yyyy-MM-dd HH:mm"
        Invoke-Step "git commit" { git -C $worktree commit -m "live data $stamp" }
    }
    # push also when nothing changed: an earlier -NoPush run may have left a commit behind
    if ($NoPush) {
        Write-Log "Committed; push skipped (-NoPush)"
    } else {
        Invoke-Step "git push" { git -C $worktree push $Remote $Branch }
        Write-Log "Pushed"
    }
} catch {
    Write-Log ("ERROR: " + $_.Exception.Message)
    exit 1
}
