# Keep the laptop from idle-sleeping until chain.sh writes AWDFT_DONE, at most 2 hours. (Closing the lid can still sleep it.)
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$log = 'D:\wnn_connectome_starterpack\next\runs\awdft_20261113\chain.log'
$deadline = (Get-Date).AddHours(2)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'AWDFT_DONE' -Quiet)) { break }
    Start-Sleep -Seconds 60
}
[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null   # ES_CONTINUOUS only: normal sleep again
