param(
    [Parameter(Mandatory = $true)]
    [string] $ScriptsDirectory,
    [ValidateSet("Prepare", "Apply")]
    [string] $Mode = "Prepare",
    [string] $Repository = "Indigo2233/DWT-Drizzle",
    [string] $TagPrefix = "wbpp-rust-",
    [int] $CheckIntervalHours = 6
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Write-UpdateStatus([string] $Message)
{
    Write-Output ("[DWT-UPDATE] " + $Message)
}

function Read-JsonFile([string] $Path)
{
    if (!(Test-Path -LiteralPath $Path -PathType Leaf))
    {
        return $null
    }
    try
    {
        return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    }
    catch
    {
        return $null
    }
}

function Remove-SafeDirectory([string] $Path, [string] $AllowedRoot)
{
    if (!$Path -or !(Test-Path -LiteralPath $Path))
    {
        return
    }
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $fullRoot = [System.IO.Path]::GetFullPath($AllowedRoot).TrimEnd("\") + "\"
    if (!$fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase))
    {
        throw "Refusing to remove a directory outside the update cache: $fullPath"
    }
    Remove-Item -LiteralPath $fullPath -Recurse -Force
}

function Test-WritableDirectory([string] $Directory)
{
    $probe = Join-Path $Directory (".dwt-update-write-test-" + [guid]::NewGuid().ToString("N"))
    try
    {
        New-Item -ItemType File -Path $probe -ErrorAction Stop | Out-Null
        Remove-Item -LiteralPath $probe -Force
        return $true
    }
    catch
    {
        if (Test-Path -LiteralPath $probe)
        {
            Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        }
        return $false
    }
}

function Download-UpdateAsset([string] $Uri, [string] $OutputPath)
{
    $webRequestError = $null
    try
    {
        Invoke-WebRequest -Uri $Uri -OutFile $OutputPath -UseBasicParsing -TimeoutSec 60
        if ((Test-Path -LiteralPath $OutputPath -PathType Leaf) -and
            (Get-Item -LiteralPath $OutputPath).Length -gt 0)
        {
            return
        }
    }
    catch
    {
        $webRequestError = $_
    }

    Remove-Item -LiteralPath $OutputPath -Force -ErrorAction SilentlyContinue
    $curl = Join-Path $env:SystemRoot "System32\curl.exe"
    if (Test-Path -LiteralPath $curl -PathType Leaf)
    {
        & $curl "--location" "--fail" "--silent" "--show-error" "--retry" "2" `
            "--retry-delay" "2" "--connect-timeout" "15" "--max-time" "120" `
            "--ssl-no-revoke" "--output" $OutputPath $Uri
        if ($LASTEXITCODE -eq 0 -and
            (Test-Path -LiteralPath $OutputPath -PathType Leaf) -and
            (Get-Item -LiteralPath $OutputPath).Length -gt 0)
        {
            return
        }
    }

    Remove-Item -LiteralPath $OutputPath -Force -ErrorAction SilentlyContinue
    if ($webRequestError)
    {
        $detail = $webRequestError.Exception.Message
    }
    else
    {
        $detail = "curl.exe is unavailable."
    }
    throw "Could not download the update asset. $detail"
}

function Save-State([string] $Path, [hashtable] $State)
{
    $parent = Split-Path -Parent $Path
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    $State | ConvertTo-Json -Depth 5 |
        Set-Content -LiteralPath $Path -Encoding utf8
}

function Clear-PendingState([hashtable] $State, [string] $PackagesRoot)
{
    if ($State.pendingStage)
    {
        Remove-SafeDirectory $State.pendingStage $PackagesRoot
    }
    $State.pendingReleaseTag = ""
    $State.pendingAssetDigest = ""
    $State.pendingInstalledTag = ""
    $State.pendingInstaller = ""
    $State.pendingBackend = ""
    $State.pendingStage = ""
}

$scriptsRoot = [System.IO.Path]::GetFullPath($ScriptsDirectory)
if (!(Test-Path -LiteralPath $scriptsRoot -PathType Container))
{
    throw "Installed DWT-Drizzle directory not found: $scriptsRoot"
}

$installHash = [System.Security.Cryptography.SHA256]::Create()
try
{
    $installKeyBytes = $installHash.ComputeHash(
        [System.Text.Encoding]::UTF8.GetBytes($scriptsRoot.ToLowerInvariant()))
}
finally
{
    $installHash.Dispose()
}
$installKey = -join ($installKeyBytes[0..7] | ForEach-Object { $_.ToString("x2") })
$cacheRoot = Join-Path ([Environment]::GetFolderPath("LocalApplicationData")) (
    "DWT-Drizzle\updates\" + $installKey)
$packagesRoot = Join-Path $cacheRoot "packages"
$stateFile = Join-Path $cacheRoot "state.json"
New-Item -ItemType Directory -Path $packagesRoot -Force | Out-Null

$stateObject = Read-JsonFile $stateFile
$state = @{
    schema = 1
    lastCheckedAt = ""
    releaseTag = ""
    assetDigest = ""
    latestReleaseTag = ""
    latestAssetUrl = ""
    latestAssetDigest = ""
    pendingReleaseTag = ""
    pendingAssetDigest = ""
    pendingInstalledTag = ""
    pendingInstaller = ""
    pendingBackend = ""
    pendingStage = ""
}
if ($stateObject)
{
    foreach ($property in $stateObject.PSObject.Properties)
    {
        if ($state.ContainsKey($property.Name) -and $property.Value -ne $null)
        {
            $state[$property.Name] = [string]$property.Value
        }
    }
}

$installedTag = ""
$versionFile = Join-Path $scriptsRoot "dwt-wbpp-version.json"
$versionObject = Read-JsonFile $versionFile
if ($versionObject)
{
    $installedTag = [string]$versionObject.releaseTag
}
if (!$installedTag)
{
    $installedTag = [string]$state.releaseTag
}
if ($installedTag -eq "source" -or !$installedTag)
{
    Clear-PendingState $state $packagesRoot
    Save-State $stateFile $state
    Write-UpdateStatus "Source installation detected. Automatic update is skipped until a release installer records the installed release tag."
    exit 0
}

if ($Mode -eq "Apply")
{
    if (!$state.pendingReleaseTag -or !$state.pendingInstaller -or !$state.pendingBackend)
    {
        Write-UpdateStatus "No prepared update is waiting for installation."
        exit 0
    }
    if (!$state.pendingInstalledTag -or $state.pendingInstalledTag -ne $installedTag)
    {
        $preparedInstalledTag = [string]$state.pendingInstalledTag
        Clear-PendingState $state $packagesRoot
        Save-State $stateFile $state
        Write-UpdateStatus (
            "Prepared update belongs to installed release " + $preparedInstalledTag +
            ", current release is " + $installedTag + ". The stale package was discarded."
        )
        exit 0
    }
    if (!(Test-Path -LiteralPath $state.pendingInstaller -PathType Leaf) -or
        !(Test-Path -LiteralPath $state.pendingBackend -PathType Leaf))
    {
        Clear-PendingState $state $packagesRoot
        Save-State $stateFile $state
        throw "The prepared update package is incomplete. It will be downloaded again on the next run."
    }
    if (!(Test-WritableDirectory $scriptsRoot))
    {
        throw "The DWT-Drizzle installation directory is not writable. Run the installer as administrator or install under a writable PixInsight scripts directory."
    }

    $pendingReleaseTag = [string]$state.pendingReleaseTag
    $pendingAssetDigest = [string]$state.pendingAssetDigest
    $pendingInstaller = [string]$state.pendingInstaller
    $pendingBackend = [string]$state.pendingBackend
    $pendingStage = [string]$state.pendingStage
    $pixInsightScripts = Split-Path -Parent $scriptsRoot
    try
    {
        & $pendingInstaller `
            -PixInsightScripts $pixInsightScripts `
            -BackendPath $pendingBackend `
            -ReleaseTag $pendingReleaseTag `
            -AssetDigest $pendingAssetDigest

        $currentState = @{
            schema = 1
            lastCheckedAt = [string]$state.lastCheckedAt
            releaseTag = $pendingReleaseTag
            assetDigest = $pendingAssetDigest
            latestReleaseTag = [string]$state.latestReleaseTag
            latestAssetUrl = [string]$state.latestAssetUrl
            latestAssetDigest = [string]$state.latestAssetDigest
            pendingReleaseTag = ""
            pendingAssetDigest = ""
            pendingInstalledTag = ""
            pendingInstaller = ""
            pendingBackend = ""
            pendingStage = ""
        }
        Save-State $stateFile $currentState
        Remove-SafeDirectory $pendingStage $packagesRoot
        Write-UpdateStatus (
            "Updated to " + $pendingReleaseTag +
            ". Subsequent pipeline builds will use this version."
        )
        exit 0
    }
    catch
    {
        Save-State $stateFile $state
        throw
    }
}

$now = [DateTimeOffset]::UtcNow
$cacheFresh = $false
if ($state.lastCheckedAt -and $state.latestReleaseTag -and $state.latestAssetUrl)
{
    try
    {
        $lastChecked = [DateTimeOffset]::Parse([string]$state.lastCheckedAt)
        $cacheFresh = ($now - $lastChecked).TotalHours -lt [Math]::Max(0, $CheckIntervalHours)
    }
    catch
    {
        $cacheFresh = $false
    }
}

$forceReleaseRefresh = $false
if ($cacheFresh -and $state.latestReleaseTag -and $installedTag -and
    $installedTag -ne $state.latestReleaseTag -and
    $installedTag -ne $state.pendingReleaseTag)
{
    $forceReleaseRefresh = $true
}

$releaseList = @()
if (!$cacheFresh -or $forceReleaseRefresh)
{
    $headers = @{
        Accept = "application/vnd.github+json"
        "User-Agent" = "DWT-Drizzle-WBPP-Updater"
    }
    if ($env:GITHUB_TOKEN)
    {
        $headers.Authorization = "Bearer " + $env:GITHUB_TOKEN
    }
    $releaseUri = "https://api.github.com/repos/$Repository/releases?per_page=30"
    $releaseResponse = Invoke-RestMethod -Uri $releaseUri -Headers $headers -Method Get -TimeoutSec 20
    $releaseList = @($releaseResponse | ForEach-Object { $_ })
    $release = $releaseList |
        Where-Object {
            !$_.draft -and
            $_.tag_name -like ($TagPrefix + "*") -and
            @($_.assets | Where-Object { $_.name -match '^DWT-Drizzle-WBPP-win64-.*\.zip$' }).Count -gt 0
        } |
        Sort-Object { [DateTime]$_.published_at } -Descending |
        Select-Object -First 1
    if (!$release)
    {
        throw "No Windows WBPP release found for tag prefix '$TagPrefix'."
    }
    $asset = @(
        $release.assets |
            Where-Object { $_.name -match '^DWT-Drizzle-WBPP-win64-.*\.zip$' }
    )[0]
    $state.lastCheckedAt = $now.ToString("o")
    $state.latestReleaseTag = [string]$release.tag_name
    $state.latestAssetUrl = [string]$asset.browser_download_url
    $state.latestAssetDigest = [string]$asset.digest
    Save-State $stateFile $state
}

if ($installedTag -eq [string]$state.latestReleaseTag)
{
    Clear-PendingState $state $packagesRoot
    Save-State $stateFile $state
    Write-UpdateStatus ("Already current: " + $state.latestReleaseTag)
    exit 0
}

if ($releaseList.Count -gt 0)
{
    $installedReleaseKnown = @(
        $releaseList |
            Where-Object { [string]$_.tag_name -eq $installedTag }
    ).Count -gt 0
    if (!$installedReleaseKnown)
    {
        try
        {
            $escapedInstalledTag = [Uri]::EscapeDataString($installedTag)
            $installedRelease = Invoke-RestMethod `
                -Uri ("https://api.github.com/repos/$Repository/releases/tags/" + $escapedInstalledTag) `
                -Headers $headers `
                -Method Get `
                -TimeoutSec 20
            $installedReleaseKnown = [string]$installedRelease.tag_name -eq $installedTag
        }
        catch
        {
            $statusCode = 0
            if ($_.Exception.Response -and $_.Exception.Response.StatusCode)
            {
                $statusCode = [int]$_.Exception.Response.StatusCode
            }
            if ($statusCode -ne 404)
            {
                Clear-PendingState $state $packagesRoot
                Save-State $stateFile $state
                Write-UpdateStatus (
                    "Could not verify installed release " + $installedTag +
                    ". Automatic update is skipped to prevent a downgrade."
                )
                exit 0
            }
            $installedReleaseKnown = $false
        }
        if (!$installedReleaseKnown)
        {
            Clear-PendingState $state $packagesRoot
            Save-State $stateFile $state
            Write-UpdateStatus (
                "Installed release " + $installedTag +
                " is not present in GitHub releases. Automatic update is skipped to prevent a downgrade."
            )
            exit 0
        }
    }
}

if ($state.pendingReleaseTag -eq $state.latestReleaseTag -and
    $state.pendingInstaller -and $state.pendingBackend -and
    (Test-Path -LiteralPath $state.pendingInstaller -PathType Leaf) -and
    (Test-Path -LiteralPath $state.pendingBackend -PathType Leaf))
{
    Write-UpdateStatus ("Update already prepared: " + $state.pendingReleaseTag)
    exit 0
}

if (!(Test-WritableDirectory $scriptsRoot))
{
    Write-UpdateStatus (
        "Update " + $state.latestReleaseTag +
        " is available, but the installation directory is not writable. Run Install-WBPP.cmd as administrator."
    )
    exit 0
}

Clear-PendingState $state $packagesRoot
Save-State $stateFile $state
$tagToken = ([string]$state.latestReleaseTag).Replace("/", "_").Replace("\", "_")
$stage = Join-Path $packagesRoot ("pending-" + $tagToken)
Remove-SafeDirectory $stage $packagesRoot
New-Item -ItemType Directory -Path $stage -Force | Out-Null
try
{
    $archive = Join-Path $stage "package.zip"
    $extract = Join-Path $stage "package"
    if ($state.latestAssetDigest -notmatch '^sha256:([0-9a-fA-F]{64})$')
    {
        throw "GitHub did not provide a valid SHA-256 digest for the update asset. Automatic installation was refused."
    }
    $expectedDigest = $Matches[1].ToLowerInvariant()
    Write-UpdateStatus ("Downloading " + $state.latestReleaseTag + " from " + $state.latestAssetUrl)
    Download-UpdateAsset $state.latestAssetUrl $archive

    $actualDigest = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualDigest -ne $expectedDigest)
    {
        throw "Downloaded update failed SHA-256 verification."
    }

    Expand-Archive -LiteralPath $archive -DestinationPath $extract
    $installer = @(
        Get-ChildItem -LiteralPath $extract -Recurse -Filter "install.ps1" |
            Where-Object { $_.FullName.Replace("/", "\") -match "\\core-rs\\wbpp\\install\.ps1$" }
    ) | Select-Object -First 1
    if (!$installer)
    {
        throw "The downloaded package does not contain core-rs/wbpp/install.ps1."
    }
    $backend = Join-Path $installer.Directory.FullName "bin\dwt-backend.exe"
    if (!(Test-Path -LiteralPath $backend -PathType Leaf))
    {
        throw "The downloaded package does not contain bin/dwt-backend.exe."
    }

    $state.pendingReleaseTag = [string]$state.latestReleaseTag
    $state.pendingAssetDigest = [string]$state.latestAssetDigest
    $state.pendingInstalledTag = $installedTag
    $state.pendingInstaller = $installer.FullName
    $state.pendingBackend = $backend
    $state.pendingStage = $stage
    Save-State $stateFile $state
    Write-UpdateStatus ("Prepared " + $state.pendingReleaseTag + " for installation.")
}
catch
{
    Remove-SafeDirectory $stage $packagesRoot
    throw
}
