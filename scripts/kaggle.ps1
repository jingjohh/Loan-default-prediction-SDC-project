# Run a Kaggle CLI command with one of the accounts stored in .env.
# Credentials are injected into the process environment only (never written to disk).
#
# Examples:
#   .\scripts\kaggle.ps1 -Account DUKE2651 datasets list -s "loan default"
#   .\scripts\kaggle.ps1 -Account CRESHT2606 kernels status user/sdc-loan-modeling-train
param(
    [Parameter(Mandatory = $true)][string]$Account,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$KaggleArgs
)

$ErrorActionPreference = 'Stop'
$envPath = Join-Path $PSScriptRoot '..\.env'
if (-not (Test-Path $envPath)) { throw "Missing $envPath" }

$pairs = @{}
foreach ($line in Get-Content $envPath) {
    if ($line -match '^\s*([A-Za-z0-9_]+)\s*=\s*(.*)$') { $pairs[$matches[1]] = $matches[2].Trim() }
}

$key = $Account.ToUpperInvariant()
$username = $pairs["KAGGLE_USERNAME_$key"]
$token = $pairs["KAGGLE_API_TOKEN_$key"]
if (-not $username -or -not $token) { throw "No Kaggle credentials for account '$Account' in .env" }

$previousUser = $env:KAGGLE_USERNAME
$previousToken = $env:KAGGLE_API_TOKEN
try {
    $env:KAGGLE_USERNAME = $username
    $env:KAGGLE_API_TOKEN = $token
    & python -m kaggle @KaggleArgs
    exit $LASTEXITCODE
}
finally {
    $env:KAGGLE_USERNAME = $previousUser
    $env:KAGGLE_API_TOKEN = $previousToken
}
