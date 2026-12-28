param(
    [string] $PixInsightScripts,
    [string] $RepositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path,
    [string] $BackendPath,
    [string] $ReleaseTag,
    [string] $AssetDigest
)

$ErrorActionPreference = "Stop"

function Remove-TransactionDirectory([string] $Path, [string] $Root)
{
    if (!$Path -or !(Test-Path -LiteralPath $Path))
    {
        return
    }
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $fullRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd("\") + "\"
    if (!$fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase))
    {
        throw "Refusing to remove a transaction path outside the PixInsight scripts directory."
    }
    Remove-Item -LiteralPath $fullPath -Recurse -Force
}

if (!$PixInsightScripts)
{
    $roots = @(
        Join-Path $env:ProgramFiles "PixInsight"
        Get-ItemProperty -Path "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*",
            "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*" -ErrorAction SilentlyContinue |
            Where-Object { $_.DisplayName -eq "PixInsight" -and $_.InstallLocation } |
            Select-Object -ExpandProperty InstallLocation
    )
    foreach ($root in $roots)
    {
        $candidate = Join-Path $root "src\scripts"
        if (Test-Path -LiteralPath $candidate -PathType Container)
        {
            $PixInsightScripts = $candidate
            break
        }
    }
}
if (!$PixInsightScripts -or !(Test-Path -LiteralPath $PixInsightScripts -PathType Container))
{
    throw "PixInsight scripts directory not found. Pass -PixInsightScripts with the path to an existing directory."
}
$scriptsRoot = (Resolve-Path -LiteralPath $PixInsightScripts).Path
$rootFull = [System.IO.Path]::GetFullPath($scriptsRoot).TrimEnd("\") + "\"
$destination = Join-Path $scriptsRoot "DWT-Drizzle"
$transactionMarker = Join-Path $scriptsRoot ".DWT-Drizzle-install-transaction.json"
$core = Join-Path $RepositoryRoot "core-rs"
$source = Join-Path $core "wbpp"
$recoverySource = Join-Path $source "recover.ps1"
if ((Test-Path -LiteralPath $transactionMarker -PathType Leaf) -and
    (Test-Path -LiteralPath $recoverySource -PathType Leaf))
{
    & $recoverySource -ScriptsDirectory $scriptsRoot
}
Copy-Item -LiteralPath $recoverySource `
    -Destination (Join-Path $scriptsRoot "DWT-Drizzle-recover.ps1") -Force
Copy-Item -LiteralPath (Join-Path $source "stable-launcher.js") `
    -Destination (Join-Path $scriptsRoot "DWT-Drizzle-pipeline-builder-ui.js") -Force

if (!$BackendPath)
{
    $BackendPath = Join-Path $source "bin\dwt-backend.exe"
    if (!(Test-Path -LiteralPath $BackendPath -PathType Leaf))
    {
        if (!(Get-Command cargo -ErrorAction SilentlyContinue))
        {
            throw "Cargo not found. Install Rust from https://rustup.rs/ or pass -BackendPath with a Windows dwt-backend.exe."
        }
        $targetDir = Join-Path $core "target"
        cargo build --manifest-path (Join-Path $core "Cargo.toml") --target-dir $targetDir -p dwt-backend --release --locked --bin dwt-backend
        if ($LASTEXITCODE -ne 0)
        {
            throw "The Rust backend build failed (exit $LASTEXITCODE)."
        }
        $BackendPath = Join-Path $targetDir "release\dwt-backend.exe"
    }
}
if (!(Test-Path -LiteralPath $BackendPath -PathType Leaf))
{
    throw "Backend executable not found at '$BackendPath'. Pass -BackendPath to use a build in another location."
}

$versionFile = Join-Path $source "dwt-wbpp-version.json"
if (!$ReleaseTag)
{
    $releaseReadme = Join-Path $RepositoryRoot "README-zh-CN.txt"
    if (Test-Path -LiteralPath $releaseReadme -PathType Leaf)
    {
        $readmeText = Get-Content -LiteralPath $releaseReadme -Raw
        if ($readmeText -match "releases/tag/(wbpp-rust-[0-9a-fA-F]+)")
        {
            $ReleaseTag = $Matches[1]
        }
    }
}
if (!$ReleaseTag -and (Test-Path -LiteralPath $versionFile -PathType Leaf))
{
    try
    {
        $ReleaseTag = [string](Get-Content -LiteralPath $versionFile -Raw | ConvertFrom-Json).releaseTag
    }
    catch
    {
        $ReleaseTag = ""
    }
}
if (!$ReleaseTag)
{
    $ReleaseTag = "source"
}

$rootFull = [System.IO.Path]::GetFullPath($scriptsRoot).TrimEnd("\") + "\"
$transactionId = [guid]::NewGuid().ToString("N")
$staging = [System.IO.Path]::GetFullPath(
    (Join-Path $scriptsRoot (".DWT-Drizzle-staging-" + $transactionId)))
$backup = [System.IO.Path]::GetFullPath(
    (Join-Path $scriptsRoot (".DWT-Drizzle-backup-" + $transactionId)))
if (!$staging.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase) -or
    !$backup.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase))
{
    throw "Refusing to create installation transaction paths outside the PixInsight scripts directory."
}

$movedPrevious = $false
try
{
    if (Test-Path -LiteralPath $destination -PathType Container)
    {
        Copy-Item -LiteralPath $destination -Destination $staging -Recurse
    }
    else
    {
        New-Item -ItemType Directory -Path $staging -Force | Out-Null
    }

    $binaryDestination = Join-Path $staging "bin"
    New-Item -ItemType Directory -Path $binaryDestination -Force | Out-Null
    Copy-Item -LiteralPath $BackendPath -Destination (Join-Path $binaryDestination "dwt-backend.exe") -Force
    foreach ($file in @(
        "pipeline-builder.js",
        "pipeline-builder-ui.js",
        "event-script.js",
        "update.ps1",
        "dwt-backend.json.example",
        "README.md"
    ))
    {
        Copy-Item -LiteralPath (Join-Path $source $file) -Destination $staging -Force
    }
    $stagedBackend = Join-Path $binaryDestination "dwt-backend.exe"
    if ((Get-Item -LiteralPath $stagedBackend).Length -le 0)
    {
        throw "The staged backend executable is empty."
    }
    @{
        schema = 1
        releaseTag = $ReleaseTag
        assetDigest = $AssetDigest
        installedAt = (Get-Date).ToUniversalTime().ToString("o")
    } | ConvertTo-Json -Depth 3 |
        Set-Content -LiteralPath (Join-Path $staging "dwt-wbpp-version.json") -Encoding utf8
    $staleUpdateState = Join-Path $staging "dwt-wbpp-update-state.json"
    if (Test-Path -LiteralPath $staleUpdateState -PathType Leaf)
    {
        Remove-Item -LiteralPath $staleUpdateState -Force
    }
    @{
        schema = 1
        destination = $destination
        staging = $staging
        backup = $backup
        startedAt = (Get-Date).ToUniversalTime().ToString("o")
    } | ConvertTo-Json -Depth 3 |
        Set-Content -LiteralPath $transactionMarker -Encoding utf8

    if (Test-Path -LiteralPath $destination -PathType Container)
    {
        Move-Item -LiteralPath $destination -Destination $backup
        $movedPrevious = $true
    }
    Move-Item -LiteralPath $staging -Destination $destination
}
catch
{
    if (!(Test-Path -LiteralPath $destination) -and $movedPrevious -and
        (Test-Path -LiteralPath $backup -PathType Container))
    {
        Move-Item -LiteralPath $backup -Destination $destination
    }
    if (Test-Path -LiteralPath $staging)
    {
        Remove-TransactionDirectory $staging $rootFull
    }
    if ((Test-Path -LiteralPath $destination -PathType Container) -and
        (Test-Path -LiteralPath $transactionMarker -PathType Leaf))
    {
        Remove-Item -LiteralPath $transactionMarker -Force
    }
    throw
}
if ($movedPrevious -and (Test-Path -LiteralPath $backup))
{
    try
    {
        Remove-TransactionDirectory $backup $rootFull
    }
    catch
    {
        Write-Warning "The previous installation backup could not be removed: $backup"
    }
}
if (Test-Path -LiteralPath $transactionMarker -PathType Leaf)
{
    Remove-Item -LiteralPath $transactionMarker -Force
}

Write-Output "Installed DWT-Drizzle WBPP scripts in $destination"
Write-Output "Select $(Join-Path $scriptsRoot 'DWT-Drizzle-pipeline-builder-ui.js') in WBPP > Pipeline > Pipeline scripting > Pipeline builder."
