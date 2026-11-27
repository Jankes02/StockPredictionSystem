<#
Registers a Windows Task Scheduler job that runs the paper-trading bot on
weekdays. Run it yourself once (it is never executed automatically):

    powershell -ExecutionPolicy Bypass -File scripts\install_task_scheduler.ps1            # dry-run mode
    powershell -ExecutionPolicy Bypass -File scripts\install_task_scheduler.ps1 -Live      # submit paper orders
    powershell -ExecutionPolicy Bypass -File scripts\install_task_scheduler.ps1 -Live -Publish
                                                    # ...then publish live.json to the site (publish_site_data.ps1)

The bot validates the market-on-open submission window itself (19:00 ET on
the decision date .. 09:20 ET on the fill date), so any start between about
01:00 and 15:00 Warsaw time works. "StartWhenAvailable" catches up after a
missed start (e.g. the computer was off). Remove with:
    Unregister-ScheduledTask -TaskName "StockPredictionSystem paper bot" -Confirm:$false
#>
param(
    [string]$At = "09:00",
    [switch]$Live,
    [switch]$Publish
)

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$script = Join-Path $repo "scripts\run_live_bot.py"
$arguments = "`"$script`" --config config_live_us.yaml"
if (-not $Live) { $arguments += " --dry-run" }

$actions = @(New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $repo)
if ($Publish) {
    # runs after the bot finishes (actions of one task run in sequence)
    $publish = Join-Path $repo "scripts\publish_site_data.ps1"
    $actions += New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$publish`"" -WorkingDirectory $repo
}
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 10)

Register-ScheduledTask -TaskName "StockPredictionSystem paper bot" -Action $actions -Trigger $trigger `
    -Settings $settings -Description "Daily Alpaca paper-trading cycle (market-on-open orders)" -Force
Write-Host "Registered: $python $arguments (weekdays at $At)$(if ($Publish) { ', then publish_site_data.ps1' })"
