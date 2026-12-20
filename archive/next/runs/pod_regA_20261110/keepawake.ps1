# Keep the laptop from idle-sleeping until post_regA.sh writes POST_DONE (finisher + packaging), at most 6 hours.
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$log = (Get-ChildItem 'D:\wnn_connectome_starterpack\next\runs' -Directory -Filter 'pod_regA_2*' | Sort-Object Name | Select-Object -Last 1).FullName + '\post.log'
$deadline = (Get-Date).AddHours(6)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'POST_DONE' -Quiet)) { break }
    Start-Sleep -Seconds 60
}
[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null   # ES_CONTINUOUS only: normal sleep again
