# Keep the laptop from idle-sleeping (display may still turn off) until the Hold & Strike post-processing writes POST_DONE,
# at most 5 hours. Reverts automatically when this process exits.
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$log = 'D:\wnn_connectome_starterpack\next\runs\pod_hs_20261109\post.log'
$deadline = (Get-Date).AddHours(5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'POST_DONE' -Quiet)) { break }
    Start-Sleep -Seconds 60
}
[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null   # ES_CONTINUOUS only: normal sleep again
