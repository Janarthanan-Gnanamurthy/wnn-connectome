# Keep the batch-Pearson chain's training processes at AboveNormal priority. Exits at PB_DONE (or after 6 hours).
$log = "D:\wnn_connectome_starterpack\next\runs\pb_20261107\chain.log"
$deadline = (Get-Date).AddHours(6)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "PB_DONE" -Quiet)) { break }
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match "PB42|PB43|ftPB|pb_report"
    } | ForEach-Object {
        try { $p = Get-Process -Id $_.ProcessId -ErrorAction Stop; if ($p.PriorityClass -ne 'AboveNormal') { $p.PriorityClass = 'AboveNormal' } } catch {}
    }
    Start-Sleep -Seconds 20
}
