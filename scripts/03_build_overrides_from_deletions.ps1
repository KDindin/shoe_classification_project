# Local: turn deleted review-pack images into data/label_overrides.csv (exclude rows).
# PowerShell version (no Python needed on Windows).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\03_build_overrides_from_deletions.ps1 -Folder "C:\path\to\review_pack" [-Out shoe_classification_project\data\label_overrides.csv]
#
# <Folder> is where you extracted review_pack.zip (it contains files.csv and images\).
# Delete the mislabelled pictures under images\ first (folder name = class label).
# Every image from files.csv that is no longer on disk becomes an exclude row.

param(
  [Parameter(Mandatory=$true)][string]$Folder,
  [string]$Out = "label_overrides.csv",
  [string]$Existing = ""
)

$ErrorActionPreference = "Stop"
$filesCsv = Join-Path $Folder "files.csv"
if (-not (Test-Path -LiteralPath $filesCsv)) { throw "files.csv not found in $Folder" }

$files = Import-Csv -LiteralPath $filesCsv
$present = @(); $deleted = @()
foreach ($r in $files) {
  $p = Join-Path $Folder $r.zip_path
  if (Test-Path -LiteralPath $p) { $present += $r } else { $deleted += $r }
}
"pack images: $($files.Count) | still present: $($present.Count) | deleted: $($deleted.Count)"

if ($files.Count -gt 0 -and $deleted.Count -gt 0.5 * $files.Count) {
  throw "REFUSING: $($deleted.Count) of $($files.Count) images are missing - that looks like an incomplete extraction, not a review. Extract review_pack.zip fully and run again."
}
if ($deleted.Count -gt 200 -and $deleted.Count -gt 0.10 * $files.Count) {
  Write-Warning "$($deleted.Count) images missing ($([math]::Round($deleted.Count/$files.Count*100,1))%). If that is not intentional, Ctrl+C and check the folder."
}

$deletedRels = @{}
foreach ($r in $deleted) { $deletedRels[$r.rel] = $true }

$rows = @{}
if ($Existing -and (Test-Path -LiteralPath $Existing)) {
  foreach ($r in (Import-Csv -LiteralPath $Existing)) {
    if ($r.rel) { $rows[$r.rel] = $r }
  }
}
# existing rows for deleted files are replaced by exclude below
foreach ($r in $deleted) {
  $rows[$r.rel] = [pscustomobject]@{
    rel = $r.rel; action = "exclude"; new_class = "";
    note = "deleted locally during label review"; origin_class = $r.class_name
  }
}

$outRows = @($rows.Values | Sort-Object rel)
# Write UTF-8 WITHOUT BOM: Python's csv.DictReader (encoding="utf-8") would see
# a BOM as part of the first header name ('\ufeffrel') and skip every row.
function CsvField([string]$s) {
  if ($null -eq $s) { $s = "" }
  if ($s -match '[",\r\n]') { return '"' + ($s -replace '"', '""') + '"' }
  return $s
}
$lines = @("rel,action,new_class,note,origin_class")
foreach ($r in $outRows) {
  $lines += ((@($r.rel, $r.action, $r.new_class, $r.note, $r.origin_class) | ForEach-Object { CsvField $_ }) -join ",")
}
[System.IO.File]::WriteAllText($Out, ($lines -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))

"deleted by class:"
$deleted | Group-Object class_name | Sort-Object Name | ForEach-Object { "  $($_.Name): $($_.Count)" }
"wrote $($outRows.Count) override rows -> $Out"
if ($deleted.Count -eq 0) { "NOTE: nothing was deleted (or wrong folder) - override file only keeps earlier rows." }
