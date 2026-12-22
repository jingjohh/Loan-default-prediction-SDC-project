# Upload the modeling input to Kaggle and run the training notebook on a GPU runtime.
#
# Usage:
#   .\scripts\push_kernel.ps1 -Account CRESHT2606 -Mode all
#   Modes: data | push | status | output | all
#
# The Kaggle dataset and kernel are created under the selected account's username.
param(
    [string]$Account = 'CRESHT2606',
    [ValidateSet('data', 'push', 'status', 'output', 'all')]
    [string]$Mode = 'all'
)

$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..')
$staging = Join-Path $root 'tmp\kaggle'
$inputDir = Join-Path $staging 'input'
$kernelDir = Join-Path $staging 'kernel'
$outputDir = Join-Path $staging 'output'

# Resolve the username for this account from .env (without printing the token).
$pairs = @{}
foreach ($line in Get-Content (Join-Path $root '.env')) {
    if ($line -match '^\s*([A-Za-z0-9_]+)\s*=\s*(.*)$') { $pairs[$matches[1]] = $matches[2].Trim() }
}
$username = $pairs["KAGGLE_USERNAME_$($Account.ToUpperInvariant())"]
if (-not $username) { throw "No Kaggle username for account '$Account' in .env" }
$datasetId = "$username/sdc-loan-modeling-input"
$kernelId = "$username/sdc-loan-modeling-train"

$kaggle = Join-Path $PSScriptRoot 'kaggle.ps1'
$token = $pairs["KAGGLE_API_TOKEN_$($Account.ToUpperInvariant())"]
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$python = if (Test-Path $venvPython) { $venvPython } else { 'python' }

function Invoke-Kaggle {
    param([string[]]$Arguments, [switch]$AllowFailure)
    $previousUser = $env:KAGGLE_USERNAME
    $previousToken = $env:KAGGLE_API_TOKEN
    $previousEap = $ErrorActionPreference
    try {
        $env:KAGGLE_USERNAME = $username
        $env:KAGGLE_API_TOKEN = $token
        $ErrorActionPreference = 'Continue'   # native stderr is not a fatal error
        & $python -m kaggle @Arguments
        $code = $LASTEXITCODE
    }
    finally {
        $env:KAGGLE_USERNAME = $previousUser
        $env:KAGGLE_API_TOKEN = $previousToken
        $ErrorActionPreference = $previousEap
    }
    if ($code -ne 0 -and -not $AllowFailure) {
        throw "kaggle command failed (exit $code): $($Arguments -join ' ')"
    }
    $global:LASTEXITCODE = $code
}

if ($Mode -in @('data', 'all')) {
    if (Test-Path $inputDir) { Remove-Item -Recurse -Force $inputDir }
    New-Item -ItemType Directory -Force -Path $inputDir | Out-Null
    Copy-Item -Recurse (Join-Path $root 'src') (Join-Path $inputDir 'src')
    Copy-Item -Recurse (Join-Path $root 'configs') (Join-Path $inputDir 'configs')
    New-Item -ItemType Directory -Force -Path (Join-Path $inputDir 'data\processed') | Out-Null
    Copy-Item -Recurse (Join-Path $root 'data\processed\splits') (Join-Path $inputDir 'data\processed\splits')
    $metadata = @{
        title    = 'SDC Loan Modeling Input'
        id       = $datasetId
        licenses = @(@{ name = 'CC0-1.0' })
    } | ConvertTo-Json -Depth 5
    [System.IO.File]::WriteAllText((Join-Path $inputDir 'dataset-metadata.json'), $metadata)

    Write-Host "Uploading dataset $datasetId ..."
    Invoke-Kaggle @('datasets', 'version', '-p', $inputDir, '-m', 'modeling input update', '--dir-mode', 'zip') -AllowFailure
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Dataset does not exist yet - creating it.'
        Invoke-Kaggle @('datasets', 'create', '-p', $inputDir, '--dir-mode', 'zip')
    }
}

if ($Mode -in @('push', 'all')) {
    if (Test-Path $kernelDir) { Remove-Item -Recurse -Force $kernelDir }
    New-Item -ItemType Directory -Force -Path $kernelDir | Out-Null
    Copy-Item (Join-Path $root 'notebooks\02_modeling_kaggle.ipynb') $kernelDir
    $kernelMetadata = @{
        id                = $kernelId
        title             = 'SDC Loan Modeling Train'
        code_file         = '02_modeling_kaggle.ipynb'
        language          = 'python'
        kernel_type       = 'notebook'
        is_private        = $true
        enable_gpu        = $true
        enable_internet   = $true
        dataset_sources   = @($datasetId)
        competition_sources = @()
        kernel_sources    = @()
    } | ConvertTo-Json -Depth 5
    [System.IO.File]::WriteAllText((Join-Path $kernelDir 'kernel-metadata.json'), $kernelMetadata)

    Write-Host "Pushing kernel $kernelId ..."
    Invoke-Kaggle @('kernels', 'push', '-p', $kernelDir)
}

if ($Mode -in @('status', 'all')) {
    do {
        Start-Sleep -Seconds 60
        $status = (Invoke-Kaggle @('kernels', 'status', $kernelId)) | Out-String
        Write-Host ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $status.Trim())
    } while ($status -match 'QUEUED|RUNNING')
}

if ($Mode -in @('output', 'all')) {
    New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
    Write-Host "Downloading kernel output to $outputDir ..."
    Invoke-Kaggle @('kernels', 'output', $kernelId, '-p', $outputDir)
}
