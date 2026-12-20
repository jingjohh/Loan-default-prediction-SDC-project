# Activate the project environment: JDK 17 for PySpark + Python 3.11 venv.
# Usage:  . .\scripts\activate.ps1
# The script is idempotent: re-running it will not duplicate PATH entries.

$callerEap = $ErrorActionPreference
$ErrorActionPreference = 'Stop'

# --- 1. Pin JDK 17 ---------------------------------------------------------
$jdkCandidates = @(
    Get-ChildItem -Path (Join-Path $HOME '.jdks') -Directory -Filter 'jdk-17*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending
)

if (-not $env:JAVA_HOME -or -not (Test-Path (Join-Path $env:JAVA_HOME 'bin\java.exe'))) {
    if ($jdkCandidates.Count -eq 0) {
        throw "JDK 17 not found. Install Temurin 17 (e.g. into $HOME\.jdks) or set JAVA_HOME before running this script."
    }
    $env:JAVA_HOME = $jdkCandidates[0].FullName
}

$javaExe = Join-Path $env:JAVA_HOME 'bin\java.exe'
if (-not (Test-Path $javaExe)) {
    throw "JAVA_HOME is set to '$env:JAVA_HOME' but '$javaExe' does not exist."
}

$previousEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'   # java -version writes to stderr; do not treat it as fatal
$javaVersion = (& $javaExe -version 2>&1 | Select-Object -First 1) -join ''
$ErrorActionPreference = $previousEap
if ($javaVersion -notmatch 'version "17\.') {
    throw "JAVA_HOME must point to JDK 17, found: $javaVersion"
}

$javaBin = Join-Path $env:JAVA_HOME 'bin'
if (($env:Path -split ';') -notcontains $javaBin) {
    $env:Path = "$javaBin;$env:Path"
}

# --- 2. Hadoop winutils (Windows only, optional but removes Spark warnings) ---
if (-not $env:HADOOP_HOME) {
    $hadoopCandidates = @(
        Get-ChildItem -Path (Join-Path $HOME '.hadoop') -Directory -Filter 'hadoop-*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending
    )
    if ($hadoopCandidates.Count -gt 0 -and (Test-Path (Join-Path $hadoopCandidates[0].FullName 'bin\winutils.exe'))) {
        $env:HADOOP_HOME = $hadoopCandidates[0].FullName
    }
}
if ($env:HADOOP_HOME -and (Test-Path (Join-Path $env:HADOOP_HOME 'bin\winutils.exe'))) {
    $hadoopBin = Join-Path $env:HADOOP_HOME 'bin'
    if (($env:Path -split ';') -notcontains $hadoopBin) {
        $env:Path = "$hadoopBin;$env:Path"
    }
}

# --- 3. Activate the Python 3.11 virtual environment ----------------------
$venvActivate = Join-Path $PSScriptRoot '..\.venv\Scripts\Activate.ps1'
if (Test-Path $venvActivate) {
    & $venvActivate
    # Make sure Spark workers use the venv interpreter, not the Windows Store stub.
    $pythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
    if ($pythonExe) {
        $env:PYSPARK_PYTHON = $pythonExe
        $env:PYSPARK_DRIVER_PYTHON = $pythonExe
    }
} else {
    Write-Warning "No .venv found at '$venvActivate'. Create it with: py -V:3.11 -m venv .venv"
}

Write-Host "JAVA_HOME = $env:JAVA_HOME"
Write-Host "Java      = $javaVersion"
try { Write-Host "Python    = $((python --version) -join '')" } catch { }
try { Write-Host "PySpark   = $((python -c 'import pyspark; print(pyspark.__version__)') -join '')" } catch { }

# Dot-sourcing must not leak our strict error preference into the caller's shell.
$ErrorActionPreference = $callerEap
