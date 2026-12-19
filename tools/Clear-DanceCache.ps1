<#
  From the project root (PowerShell 5.1 or 7):
    .\tools\Clear-DanceCache.ps1
    .\tools\Clear-DanceCache.ps1 -Scope Project -Detail
    .\tools\Clear-DanceCache.ps1 -Apply
  Preview by default. -Apply still needs the operator to type CLEAR.
  Only local, replaceable files. No directory removal, links, NAS, elevation,
  user-supplied paths, downloads, environments, source videos or checkpoints.
#>
[CmdletBinding()]
param(
    [ValidateSet('All','Project','External')][string]$Scope = 'All',
    [switch]$Apply,
    [switch]$Detail,
    [switch]$WhatIf
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($WhatIf) { $Apply = $false }
$repository = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$profilePath = [Environment]::GetFolderPath('UserProfile')
$appDataPath = [Environment]::GetFolderPath('LocalApplicationData')
$projectCache = Join-Path $repository 'cache'
$rules = [Collections.Generic.List[object]]::new()
$rows = [Collections.Generic.List[object]]::new()
$selected = [Collections.Generic.List[object]]::new()
$ignoreAttributes = [IO.FileAttributes]'ReparsePoint, Offline, System, ReadOnly'
$scanUtc = [DateTime]::UtcNow
$script:skipped = 0

# Only literal directories on a local fixed drive. Reject junctions or symlinks
# anywhere in the ancestor chain, including a redirected user cache directory.
function Test-DanceLocalDirectory([IO.DirectoryInfo]$Directory) {
    try {
        $path = $Directory.FullName
        if ($path -notmatch '^[A-Za-z]:\\' -or
            [IO.DriveInfo]::new($Directory.Root.FullName).DriveType -ne [IO.DriveType]::Fixed) { return $false }
        for ($d = $Directory; $null -ne $d; $d = $d.Parent) {
            $flags = [IO.File]::GetAttributes($d.FullName)
            if (($flags -band [IO.FileAttributes]::ReparsePoint) -or
                -not ($flags -band [IO.FileAttributes]::Directory)) { return $false }
        }
        return $true
    } catch { return $false }
}

function Add-DanceRule {
    param([string]$Group, [string]$Base, [string[]]$Folders, [string]$Pattern,
          [long]$Min = 1, [int]$Days = 0, [switch]$Tree, [long]$Max = [long]::MaxValue)
    if (-not $Base) { throw 'Empty base path.' }
    $baseFull = [IO.Path]::GetFullPath($Base).TrimEnd('\') + '\'
    foreach ($sub in $Folders) {
        $dir = [IO.DirectoryInfo]::new([IO.Path]::GetFullPath((Join-Path $baseFull $sub)))
        if (-not $dir.FullName.StartsWith($baseFull,[StringComparison]::OrdinalIgnoreCase)) {
            throw "Rule escaped base directory: $sub"
        }
        $rules.Add([pscustomobject]@{
            Group=$Group; Dir=$dir; Pattern=[regex]::new($Pattern,'IgnoreCase')
            Min=$Min; Max=$Max; Before=$scanUtc.AddDays(-$Days); Tree=$Tree.IsPresent
        })
    }
}

if ($Scope -ne 'External') {
    foreach ($relative in @('PROJECT.md','scripts/action_query/dance_batch_plan.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $repository $relative) -PathType Leaf)) {
            throw 'Keep this script in the tools folder of the jia-sh repository.'
        }
    }
    # Project rules are non-recursive and match specific generated file types.
    # Do not scan work, data, artifacts, checkpoints or the new dance/roll training banks.
    $arrays = '^(?!.*(?:label|truth|target|manual|score|weight|review|mask|split|recipe|calib|clean|annotation|manifest|order|index|[._]tmp))[\w.-]+\.npy$'
    $numeric = '^\d+(?:_\d+)?\.npy$'
    # Legacy V5 and sixh renderers use *_bg.png as inputs at runtime.
    $frames = '^(?:wide|shift|portrait|near|cam)?\d+\.png$'
    Add-DanceRule 'Project / C40' $projectCache @(
        'runs/c40_expand01/features','runs/c40_pure_indoor01/C','runs/axes32/extra',
        'runs/c40_visual/B','runs/c40_visual/L','runs/c40_visual/native01/B','runs/c40_visual/native01/L'
    ) $numeric 256KB
    Add-DanceRule 'Project / sixh renders' $projectCache 'runs/sixh/packed' '^(?:old|diverse|extra|train|travel)\d+\.lz4$' 256KB
    Add-DanceRule 'Project / V4 spatial' $projectCache @(
        'v4_waist/grid336','v4_waist/grid336_original','v4_waist/restart/B20',
        'v4_waist/remix4096','v4_waist/restart/paired','v4_waist/restart/zoom_eval','v4_waist/hip1024'
    ) $numeric 256KB
    Add-DanceRule 'Project / V4 spatial' $projectCache 'v4_waist' '^(?:fixed|krgb|kfeat)\d+\.npy$' 256KB
    Add-DanceRule 'Project / V4 spatial' $projectCache 'v4_waist/dual' '^s\d+\.npy$' 256KB
    # dual_cache.py, dual_extra.py and dual_eval.py write block 7 tensors.
    # dual_train.py:load writes pooled features prefixed with "last".
    # These are the only .pt files eligible. Require the exact known tensor file sizes.
    Add-DanceRule 'Project / V4 block 7' $projectCache 'v4_waist/dual' '^[rs]?\d+\.pt$' 61932934 -Max 61933012
    Add-DanceRule 'Project / V4 pooled' $projectCache 'v4_waist/dual' '^lasts?\d+\.pt$' 7742946 -Max 7743024
    Add-DanceRule 'Project / V4 spatial' $projectCache @('v4_waist/vit_probe','v4_waist/hip1024/held','v4_waist/angle_layers') '^\d+(?:_\d+)?\.np[yz]$' 256KB
    Add-DanceRule 'Project / old runs' $projectCache @(
        'runs/semantic_v5','runs/semantic_v3','runs/semantic_v3/samples','runs/pretrain',
        'runs/verbs','runs/token_scale','runs/c40_scale','runs/local_torso/full','runs/local_torso',
        'runs/native_render','runs/lexicon','runs/factorial_v5','runs/distill/full','runs/token_timing',
        'runs/semantic_v4/samples','runs/temporal_v5/C','runs/sixh/dev','runs/sixh/test','runs/sixh/extra'
    ) $arrays 256KB
    Add-DanceRule 'Project / old runs' $projectCache 'runs/local_torso/patch' ($arrays -replace 'npy','npz') 256KB
    Add-DanceRule 'Project / old runs' $projectCache 'runs/attributes_v1' '^\d+\.npz$' 64KB
    Add-DanceRule 'Project / old features' $projectCache @(
        'features/jepa','features/jepa/probe','features/jepa/followup','features/jepa/da3',
        'features/pose_compare','features/rtm_layers','features/rtm_layers/recovery'
    ) $arrays 256KB
    Add-DanceRule 'Project / old features' $projectCache @(
        'features/rtm_layers/crop','features/rtm_layers/large','features/rtm_layers/knee',
        'features/rtm_layers/hard','features/rtm_layers/rear','features/dino_ab_cuda','pose_fill'
    ) '^[a-z]*\d+(?:_\d+)?\.np[yz]$' 64KB
    Add-DanceRule 'Project / frames' $projectCache @('render/pure','render/pure/held','render/fastscene/shards') '^s?\d+(?:_\d+)?\.npy$' 128KB
    Add-DanceRule 'Project / frames' $projectCache @('render/rgb','render/portrait_gpu','runs/pretrain','runs/token_scale') $frames
    Add-DanceRule 'Project / old action' $projectCache @(
        'action_query/v2_native','action_query/v1','action_query/extra4','action_query/real4/black',
        'action_query/real4/real','action_query/real4/portrait','action_query/real4/red',
        'action_query/real4/full1','action_query/real4/full2','action_query/real4/korean'
    ) $numeric 256KB
    Add-DanceRule 'Project / old action' $projectCache @(
        'action_query/occlusion','action_query/temporal','action_query/natural','action_query/natural_scene',
        'action_query/roll','action_query/unified8','action_query/roll_views'
    ) '^(?:last|train|test|dev|base|p|s)?\d+(?:_\d+)?\.npz$' 256KB
}

if ($Scope -ne 'Project') {
    # Never sweep Temp, Downloads, .cache, model hubs, node_modules, pnpm store,
    # venv, conda installations, browser profiles or package installation caches.
    Add-DanceRule 'External / pip' $appDataPath @('pip/Cache/http','pip/Cache/http-v2','pip/Cache/wheels') '^(?:[a-f0-9]{50,80}(\.body)?|.+\.whl|origin\.json)$' -Days 1 -Tree
    Add-DanceRule 'External / npm' $appDataPath @('npm-cache/_cacache/content-v2','npm-cache/_cacache/index-v5') '^[0-9a-f]{40,128}$' -Days 1 -Tree
    Add-DanceRule 'External / npm' $appDataPath 'npm-cache/_prebuilds' '\.(?:tar\.gz|tgz|zip)$' -Days 1
    Add-DanceRule 'External / pnpm' $appDataPath @(
        'pnpm-cache/metadata','pnpm-cache/metadata-full-v1.3','pnpm-cache/metadata-v1.3',
        'pnpm-cache/v11/metadata','pnpm-cache/v11/metadata-full','pnpm-cache/v11/metadata-full-filtered',
        'pnpm-cache/v12/metadata','pnpm-cache/v12/metadata-full'
    ) '\.jsonl?$' -Days 1 -Tree
    Add-DanceRule 'External / conda archives' $profilePath @('miniforge3/pkgs','miniconda3/pkgs','anaconda3/pkgs','.conda/pkgs') '\.(?:conda|tar\.bz2)$' -Days 1
    Add-DanceRule 'External / Go build' $appDataPath 'go-build' '^[0-9a-f]{64}-[ad]$' -Days 1 -Tree
    Add-DanceRule 'External / Go build' $profilePath '.cache/go-build' '^[0-9a-f]{64}-[ad]$' -Days 1 -Tree
    Add-DanceRule 'External / ccache' $appDataPath @('0123456789abcdef'.ToCharArray() | ForEach-Object { "ccache/$_" }) '^[0-9a-z]{24,64}[MR]$' -Days 1 -Tree
    Add-DanceRule 'External / Gradle' $profilePath '.gradle/caches/build-cache-1' '^[0-9a-f]{32,64}$' -Days 3
    Add-DanceRule 'External / GPU' $appDataPath @('NVIDIA/DXCache','NVIDIA/GLCache','D3DSCache') '\.(?:nvph|nvgl|dxcache|toc|bin)$' -Days 7 -Tree
    Add-DanceRule 'External / GPU' $appDataPath 'NVIDIA/warp/Cache' '^wp_.+\.(?:cu|ptx|cubin|meta|obj|dll|lib|exp)$' -Days 7 -Tree
    Add-DanceRule 'External / NuGet' $appDataPath 'NuGet/v3-cache' '\.dat$' -Days 3 -Tree
}

foreach ($rule in $rules) {
    if (-not $rule.Dir.Exists) { continue }
    if (-not (Test-DanceLocalDirectory $rule.Dir)) { $script:skipped++; continue }
    $pending = [Collections.Generic.Stack[IO.DirectoryInfo]]::new()
    $pending.Push($rule.Dir)
    [long]$bytes = 0
    [long]$count = 0
    while ($pending.Count -gt 0) {
        $current = $pending.Pop()
        $items = $null
        if ($Apply) { $items = [Collections.Generic.List[IO.FileInfo]]::new() }
        try {
            # The root chain was checked above. Children are enqueued only from
            # a real directory, and the complete chain is checked again on apply.
            if ([IO.File]::GetAttributes($current.FullName) -band [IO.FileAttributes]::ReparsePoint) { continue }
            foreach ($entry in $current.EnumerateFileSystemInfos()) {
                if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
                if ($entry -is [IO.DirectoryInfo]) {
                    if ($rule.Tree) { $pending.Push($entry) }
                    continue
                }
                if (($entry.Attributes -band $ignoreAttributes) -or $entry.Length -lt $rule.Min -or
                    $entry.Length -gt $rule.Max -or $entry.LastWriteTimeUtc -gt $rule.Before -or
                    -not $rule.Pattern.IsMatch($entry.Name)) { continue }
                if ($rule.Group -eq 'Project / V4 block 7' -and $entry.Length -notin @(61932934,61933005,61933012)) { continue }
                if ($rule.Group -eq 'Project / V4 pooled' -and $entry.Length -notin @(7742946,7743017,7743024)) { continue }
                $count++
                $bytes += $entry.Length
                if ($Apply) { $items.Add($entry) }
            }
        } catch { $script:skipped++ }
        if ($Apply -and $items.Count) {
            $selected.Add([pscustomobject]@{ Parent=$current; Files=$items; Rule=$rule })
        }
    }
    if ($count) {
        $rows.Add([pscustomobject]@{Group=$rule.Group; Files=$count; Bytes=$bytes; Directory=$rule.Dir.FullName})
    }
}
if ($Detail) {
    $rows | Select-Object Files, @{n='GiB';e={[math]::Round($_.Bytes/1GB,3)}}, Directory | Format-Table -AutoSize -Wrap
}
if (-not $rows.Count) { Write-Host "No eligible files. Skipped directories: $script:skipped"; return }
$rows | Group-Object Group | ForEach-Object {
    [pscustomobject]@{Group=$_.Name; Files=[long]($_.Group | Measure-Object Files -Sum).Sum;
        GiB=[math]::Round(($_.Group | Measure-Object Bytes -Sum).Sum/1GB,3)}
} | Format-Table -AutoSize
$total = ($rows | Measure-Object Bytes -Sum).Sum
$files = ($rows | Measure-Object Files -Sum).Sum
Write-Host ('Eligible {0:N0} files, {1:N2} GiB logical size. Skipped directories: {2}' -f $files,($total/1GB),$script:skipped)
if (-not $Apply) { Write-Host 'Preview only. No changes. Use -Apply to prompt for deletion.'; return }
Write-Host 'Stop other training, builds and package installers first. Caches will need rebuilding.'
Write-Host 'Only listed files will be deleted permanently, without using the Recycle Bin.'
if ((Read-Host 'Type CLEAR to proceed, or press Enter to cancel') -cne 'CLEAR') {
    Write-Host 'Cancelled. No changes.'
    return
}

[long]$removed = 0
[long]$removedBytes = 0
[long]$failed = 0
foreach ($batch in $selected) {
    $parent = $batch.Parent
    $base = $batch.Rule.Dir.FullName.TrimEnd('\') + '\'
    if (-not ($parent.FullName + '\').StartsWith($base,[StringComparison]::OrdinalIgnoreCase) -or
        -not (Test-DanceLocalDirectory $parent)) {
        $failed += $batch.Files.Count
        continue
    }
    foreach ($old in $batch.Files) {
        try {
            $now = [IO.FileInfo]::new($old.FullName)
            if (-not $now.Exists -or $now.DirectoryName -ne $parent.FullName -or
                ($now.Attributes -band $ignoreAttributes) -or $now.Length -ne $old.Length -or
                $now.LastWriteTimeUtc -ne $old.LastWriteTimeUtc -or
                $now.CreationTimeUtc -ne $old.CreationTimeUtc -or
                -not $batch.Rule.Pattern.IsMatch($now.Name)) { $failed++; continue }
            Remove-Item -LiteralPath $now.FullName -ErrorAction Stop
            $removedBytes += $old.Length
            $removed++
            if ($removed % 10000 -eq 0) { Write-Host "$removed / $files" }
        } catch {
            $failed++
            if ($failed -le 3) { Write-Warning $_.Exception.Message }
        }
    }
}
Write-Host ('Deleted {0:N0} files ({1:N2} GiB logical). Changed, locked or skipped: {2:N0}.' -f $removed,($removedBytes/1GB),$failed)
Write-Host 'Hard links and filesystem compression can reduce actual space reclaimed.'
