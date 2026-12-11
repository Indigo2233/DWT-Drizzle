param(
    [Parameter(Mandatory = $true)]
    [string] $ScriptsDirectory
)

$ErrorActionPreference = "Stop"
$scriptsRoot = [System.IO.Path]::GetFullPath($ScriptsDirectory)
if (!(Test-Path -LiteralPath $scriptsRoot -PathType Container))
{
    throw "PixInsight scripts directory not found: $scriptsRoot"
}
$rootFull = $scriptsRoot.TrimEnd("\") + "\"
$destination = Join-Path $scriptsRoot "DWT-Drizzle"
$marker = Join-Path $scriptsRoot ".DWT-Drizzle-install-transaction.json"
if (!(Test-Path -LiteralPath $marker -PathType Leaf))
{
    Write-Output "[DWT-RECOVER] No interrupted installation transaction was found."
    exit 0
}

function Get-SafePath([string] $Path)
{
    if (!$Path)
    {
        return ""
    }
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    if (!$fullPath.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase))
    {
        throw "Transaction path is outside the PixInsight scripts directory: $fullPath"
    }
    return $fullPath
}

function Remove-SafeDirectory([string] $Path)
{
    $safePath = Get-SafePath $Path
    if ($safePath -and (Test-Path -LiteralPath $safePath))
    {
        Remove-Item -LiteralPath $safePath -Recurse -Force
    }
}

try
{
    $transaction = Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
}
catch
{
    if (Test-Path -LiteralPath $destination -PathType Container)
    {
        Remove-Item -LiteralPath $marker -Force
        Write-Warning "Removed a damaged installation transaction marker; the installed directory is intact."
        Write-Output "[DWT-RECOVER] Removed a damaged transaction marker."
        exit 0
    }
    throw "An installation transaction marker is damaged and the installed directory is missing: $marker"
}
$staging = Get-SafePath $transaction.staging
$backup = Get-SafePath $transaction.backup
if (!(Test-Path -LiteralPath $destination))
{
    if ($backup -and (Test-Path -LiteralPath $backup -PathType Container))
    {
        Move-Item -LiteralPath $backup -Destination $destination
    }
    elseif ($staging -and (Test-Path -LiteralPath $staging -PathType Container))
    {
        Move-Item -LiteralPath $staging -Destination $destination
    }
}
if ($staging)
{
    Remove-SafeDirectory $staging
}
if ($backup)
{
    Remove-SafeDirectory $backup
}
Remove-Item -LiteralPath $marker -Force
Write-Output "[DWT-RECOVER] Restored the previous DWT-Drizzle installation."
