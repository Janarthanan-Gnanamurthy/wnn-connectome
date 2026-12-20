# Keep the laptop from idle-sleeping overnight until chain.log has NIGHT_DONE, at most 8 hours (closing the lid can still sleep it).
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$log = 'D:\wnn_connectome_starterpack\next\runs\sat_20261112\chain.log'
$deadline = (Get-Date).AddHours(8)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'NIGHT_DONE' -Quiet)) { break }
    Start-Sleep -Seconds 60
}
[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
