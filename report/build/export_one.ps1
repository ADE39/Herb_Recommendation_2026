param([string]$in, [string]$out)
$ErrorActionPreference = 'Stop'
"start $(Get-Date -Format HH:mm:ss)" | Out-File "$out.log" -Encoding utf8
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($in, $false, $true, $false)
  "opened" | Out-File "$out.log" -Append -Encoding utf8
  $doc.ExportAsFixedFormat($out, 17)
  "exported pages=$($doc.ComputeStatistics(2))" | Out-File "$out.log" -Append -Encoding utf8
  $doc.Close($false)
} catch { "ERROR: $($_.Exception.Message)" | Out-File "$out.log" -Append -Encoding utf8 }
finally { $word.Quit() }
