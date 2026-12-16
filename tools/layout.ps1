#Requires -Version 5.1
[CmdletBinding(SupportsShouldProcess)]
param([switch]$Initialize, [switch]$Check)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$groups = [ordered]@{
  'cache/features' = 'jepa resnext_probe dino dino_ab dino_ab_cuda rtm_layers pose_compare'
  'cache/render' = 'checkview deepview finalview fixedfov freshview held test15 variations vis1 visview blindrgb fovtrain multi stress frames fullrgb rgb extra_rgb rocket_rgb multiviewframes fixedframes referenceframes overlayframes retrainedframes rtmposeframes depthframes visual_depthframes fastscene pure spatial26 spatial26b portrait_gpu'
  'cache/runs' = 'factorial_v5 semantic_proto semantic_v3 semantic_v4 semantic_v5 v4_data_audit local_torso ablation attributes_v1 axes32 body_pretrain dense distill lexicon motion pretrain recombine scale scale10k sixh token_scale token_timing torso verbs'
  'data/local' = 'readywear rocket validation BV1FyHX6zEUN BV1rRhGekE4N motion_bridge manual_audit'
}
function Get-ProjectPath([string]$relative) {
  $full = [IO.Path]::GetFullPath((Join-Path $root $relative))
  if (-not $full.StartsWith($root + '\',[StringComparison]::OrdinalIgnoreCase)) {throw "Outside project $full"}
  return $full
}
function Test-ParentDirectories([string]$path) {
  $parent = Split-Path -Parent $path
  while ($parent -ne $root) {
    if ((Test-Path -LiteralPath $parent) -and ((Get-Item -LiteralPath $parent -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
      throw "Refusing redirected parent $parent"
    }
    $parent = Split-Path -Parent $parent
  }
}
$count = 0
foreach ($category in $groups.Keys) {
  foreach ($name in $groups[$category].Split(' ')) {
    $old = Get-ProjectPath "work/$name"
    $new = Get-ProjectPath "$category/$name"
    Test-ParentDirectories $old
    Test-ParentDirectories $new
    $src = Get-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
    $dst = Get-Item -LiteralPath $new -Force -ErrorAction SilentlyContinue
    if ($dst -and (-not $dst.PSIsContainer -or ($dst.Attributes -band [IO.FileAttributes]::ReparsePoint))) {throw "Unexpected target $new"}
    if ($src -and ($src.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
      if ($src.LinkType -ne 'Junction' -or $src.Target -ne $new -or -not $dst) {throw "Wrong junction $old"}
      $count++
      continue
    }
    if ($src -and ($dst -or -not $src.PSIsContainer)) {throw "Path conflict $old"}
    if ($Check) {
      if ($src -or $dst) {throw "Missing junction $old"}
      continue
    }
    if (-not ($src -or $dst -or $Initialize)) {continue}
    if (-not $PSCmdlet.ShouldProcess($new, "Store files here and link $old")) {continue}
    foreach ($path in @($old,$new)) {
      $null = [IO.Directory]::CreateDirectory((Split-Path -Parent $path))
    }
    if ($src) {Move-Item -LiteralPath $old -Destination $new}
    elseif (-not $dst) {$null = [IO.Directory]::CreateDirectory($new)}
    try {
      $null = New-Item -ItemType Junction -Path $old -Target $new
    } catch {
      if ($src -and -not (Test-Path -LiteralPath $old)) {Move-Item -LiteralPath $new -Destination $old}
      throw
    }
    $count++
  }
}
Write-Output "Verified or created $count junctions"

# Node resolves script junctions before looking for dependencies.
$modules = Get-ProjectPath 'work/node_modules'
$shared = Get-ProjectPath 'cache/node_modules'
if (Test-Path -LiteralPath $modules) {
  Test-ParentDirectories $shared
  if (Test-Path -LiteralPath $shared) {
    $entry = Get-Item -LiteralPath $shared
    if ($entry.LinkType -ne 'Junction' -or $entry.Target -ne $modules) {throw "Unexpected $shared"}
  } elseif ($Check) {throw "Missing $shared"}
  elseif ($PSCmdlet.ShouldProcess($shared, 'Reuse workspace Node dependencies')) {
    $null = New-Item -ItemType Junction -Path $shared -Target $modules
  }
}
