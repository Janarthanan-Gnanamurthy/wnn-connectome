# Keep the adapter chain's training processes at AboveNormal priority (Windows throttles hidden background processes).
# Exits when runs\adapter_20261107\chain.log reports ADP_DONE (or after 4 hours).
$log = "D:\wnn_connectome_starterpack\next\runs\adapter_20261107\chain.log"
$deadline = (Get-Date).AddHours(4)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "ADP_DONE" -Quiet)) { break }
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match "ADP42|ADP43|C43|adapter_report"
    } | ForEach-Object {
        try { $p = Get-Process -Id $_.ProcessId -ErrorAction Stop; if ($p.PriorityClass -ne 'AboveNormal') { $p.PriorityClass = 'AboveNormal' } } catch {}
    }
    Start-Sleep -Seconds 20
}
