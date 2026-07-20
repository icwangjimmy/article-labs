$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".venv-ci"

function Invoke-CheckedPython {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code ${LASTEXITCODE}: $($Arguments -join ' ')"
    }
}

Push-Location $Root
try {
    if (-not (Test-Path $Venv)) {
        python -m venv $Venv
        if ($LASTEXITCODE -ne 0) {
            throw "Unable to create CI virtual environment."
        }
    }
    if ($env:OS -eq "Windows_NT") {
        $Python = Join-Path $Venv "Scripts\python.exe"
    }
    else {
        $Python = Join-Path $Venv "bin/python"
    }
    Invoke-CheckedPython -Arguments @("-m", "pip", "install", "-r", "requirements-ci.txt")
    Invoke-CheckedPython -Arguments @("-m", "pip", "install", "-e", ".", "--no-deps", "--no-build-isolation")
    Invoke-CheckedPython -Arguments @("scripts/generate_control_data.py")
    Invoke-CheckedPython -Arguments @("-m", "pytest", "-q")
}
finally {
    Pop-Location
}
