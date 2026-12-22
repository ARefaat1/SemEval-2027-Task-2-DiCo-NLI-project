<#
.SYNOPSIS
Creates (if needed) a PRIVATE GitHub repository and uploads the 15 verified
ens_cv5_slsqp_check checkpoints, SHA256SUMS.txt, and weights_manifest.json to a
GitHub Release with licence notices.

.DESCRIPTION
Safety checks:
  - Requires an authenticated `gh` session (`gh auth login --web`).
  - Refuses to upload if the target repository is public.
  - Verifies every local checkpoint matches docs/bonus/weights_manifest.json before upload.

.EXAMPLE
.\scripts\upload_weights_release.ps1 -Repo "ARefaat1/dico-nli-ens-weights" -Tag "v1.0-ens-cv5-slsqp"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Repo,

    [string]$Tag = "v1.0-ens-cv5-slsqp",
    [string]$Title = "DiCo-NLI ens_cv5_slsqp_check Weights (15 fp32 folds — Research/Non-Commercial)"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ManifestPath = Join-Path $RepoRoot "docs\bonus\weights_manifest.json"
$ShaPath = Join-Path $RepoRoot "docs\bonus\SHA256SUMS.txt"
$NoticePath = Join-Path $RepoRoot "docs\bonus\RELEASE_LICENCE_NOTICE.md"

$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
$gh = if ($ghCmd) { $ghCmd.Source } else { "C:\Program Files\GitHub CLI\gh.exe" }
if (-not (Test-Path $gh)) {
    throw "GitHub CLI (gh) not found. Install it first or add it to PATH."
}

Write-Host "1. Checking GitHub CLI authentication..."
& $gh auth status
if ($LASTEXITCODE -ne 0) {
    throw "Not logged in to GitHub CLI. Run: gh auth login --web"
}

Write-Host "2. Ensuring target repository '$Repo' exists and is PRIVATE..."
$repoJson = & $gh repo view $Repo --json isPrivate,nameWithOwner 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "   Repository '$Repo' not found — creating it as PRIVATE..."
    & $gh repo create $Repo --private --description "Private model checkpoints for SemEval-2027 DiCo-NLI ens_cv5_slsqp_check (research/non-commercial)"
    if ($LASTEXITCODE -ne 0) { throw "Failed to create private repository '$Repo'." }
    $repoJson = & $gh repo view $Repo --json isPrivate,nameWithOwner
    if ($LASTEXITCODE -ne 0) { throw "Failed to verify newly created repository '$Repo'." }
}

$repoInfo = $repoJson | ConvertFrom-Json
if (-not $repoInfo.isPrivate) {
    throw "ABORTED: Repository '$($repoInfo.nameWithOwner)' is PUBLIC. Refusing to upload weights to a public repo."
}
Write-Host "   Confirmed PRIVATE repository: $($repoInfo.nameWithOwner)"

Write-Host "3. Verifying local checkpoints against manifest..."
$manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json
$stagingDir = Join-Path ([System.IO.Path]::GetTempPath()) "diconli_release_stage_$([guid]::NewGuid().ToString('N').Substring(0,8))"
New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null

try {
    $assets = @()
    foreach ($entry in $manifest.files) {
        $src = Join-Path $RepoRoot ($entry.local_path -replace '/', '\')
        if (-not (Test-Path $src)) {
            throw "Missing local checkpoint: $src"
        }
        $actualHash = (Get-FileHash -Path $src -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $entry.sha256.ToLowerInvariant()) {
            throw "SHA-256 mismatch for $src! Expected $($entry.sha256), got $actualHash"
        }
        $dst = Join-Path $stagingDir $entry.release_asset_name
        # Hard link on same drive if possible, otherwise copy
        try {
            New-Item -ItemType HardLink -Path $dst -Target $src -ErrorAction Stop | Out-Null
        } catch {
            Copy-Item -Path $src -Destination $dst -Force
        }
        $assets += $dst
        Write-Host "   OK: $($entry.release_asset_name) ($($entry.size_mb) MB)"
    }

    $assets += $ShaPath
    $assets += $ManifestPath

    Write-Host "4. Creating or updating Release '$Tag' in private repo '$($repoInfo.nameWithOwner)'..."
    & $gh release view $Tag --repo $repoInfo.nameWithOwner 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        & $gh release create $Tag `
            --repo $repoInfo.nameWithOwner `
            --title $Title `
            --notes-file $NoticePath
        if ($LASTEXITCODE -ne 0) { throw "Failed to create release '$Tag'." }
    } else {
        Write-Host "   Release '$Tag' already exists; uploading/replacing assets..."
    }

    Write-Host "5. Uploading $($assets.Count) assets (15 checkpoints + SHA256SUMS.txt + weights_manifest.json)..."
    foreach ($asset in $assets) {
        $name = Split-Path $asset -Leaf
        Write-Host "   Uploading $name ..."
        & $gh release upload $Tag $asset --repo $repoInfo.nameWithOwner --clobber
        if ($LASTEXITCODE -ne 0) { throw "Failed to upload $name." }
    }

    Write-Host ""
    Write-Host "DONE! All 15 checkpoints and checksums uploaded to PRIVATE release:"
    Write-Host "  https://github.com/$($repoInfo.nameWithOwner)/releases/tag/$Tag"
}
finally {
    if (Test-Path $stagingDir) {
        Remove-Item -Path $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
