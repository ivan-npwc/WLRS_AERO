# WLRS AERO: installs the program's own (portable) Python into <program>\python.
# Started by the "Install components" button on the first start page (launcher.ps1).
# Nothing is installed into Windows, no admin rights. Needs internet once:
#   Python embeddable package (python.org) + numpy, opencv-python-headless,
#   onnxruntime (ONNX Runtime, CPU only: the GPU package did not install on every computer)
#   and msvc-runtime (the Visual C++ DLLs ONNX Runtime needs,
#   put into the program folder: no Visual C++ Redistributable / admin rights needed) (PyPI).
# After that the whole program folder can be copied to another computer as is.
param([string]$LogFile = '')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
# a company proxy that asks for the Windows sign-in: give it (downloads by this script; pip uses
# the proxy of the Windows settings by itself)
try { [Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials } catch { }
$env:PYTHONUTF8 = '1'                       # pip's messages in UTF-8 (see launcher.ps1)
$env:PYTHONIOENCODING = 'utf-8'

$Version = '3.12.10'
$Base = Split-Path $PSScriptRoot -Parent
$Py   = Join-Path $Base 'python'
$Exe  = Join-Path $Py 'python.exe'
$Tmp  = Join-Path $env:TEMP ('wlrs_setup_tmp_{0}' -f $PID)

function Log([string]$t) {
    Write-Host $t
    if ($LogFile) { [IO.File]::AppendAllText($LogFile, $t + "`n", [Text.Encoding]::UTF8) }
}
function Run([string]$exe, [string[]]$a) {
    # native programs write warnings to stderr: log them, judge by the exit code only
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @a 2>&1 | ForEach-Object { $s = "$_".TrimEnd(); if ($s) { Log ('    ' + $s) } }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    return $code
}
function Test-Ok([string]$exe, [string[]]$a) {
    # silent check: only the exit code matters (e.g. "is pip there?")
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @a 2>&1 | Out-Null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    return $ok
}
function Get-File([string]$url, [string]$out, [string]$what) {
    Log "    downloading $what ..."
    Invoke-WebRequest -UseBasicParsing $url -OutFile $out
    Log ('    {0:N1} MB' -f ((Get-Item -LiteralPath $out).Length / 1MB))
}

try {
    New-Item -ItemType Directory -Force $Tmp | Out-Null
    Log "Folder: $Py"
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'this program needs 64-bit Windows (10 or 11)' }
    if ($Py -match '\\OneDrive') {
        Log '    NOTE: the program folder is inside OneDrive. If the installation fails, move the WLRS_AERO'
        Log '    folder out of OneDrive (e.g. to C:\WLRS_AERO) and start it again.'
    }
    if ($Py.Length -gt 110) {
        Log '    NOTE: the program folder path is long. If the installation fails, move the WLRS_AERO'
        Log '    folder higher up (e.g. to C:\WLRS_AERO): Windows limits the length of file paths.'
    }
    $fresh = -not (Test-Path -LiteralPath $Exe)

    if ($fresh) {
        Log "1/3  Python $Version (python.org)"
        $zip = Join-Path $Tmp 'python.zip'
        Get-File "https://www.python.org/ftp/python/$Version/python-$Version-embed-amd64.zip" $zip 'Python'
        Expand-Archive -LiteralPath $zip -DestinationPath $Py -Force
        # the embeddable package ignores site-packages until "import site" is enabled
        $pth = Get-ChildItem -LiteralPath $Py -Filter 'python*._pth' | Select-Object -First 1
        (Get-Content -LiteralPath $pth.FullName) -replace '^#\s*import site', 'import site' |
            Set-Content -LiteralPath $pth.FullName -Encoding Ascii
        Log '    done'
    } else {
        Log '1/3  Python is already there'
    }

    if (-not (Test-Ok $Exe @('-m', 'pip', '--version'))) {
        Log '2/3  pip'
        $gp = Join-Path $Tmp 'get-pip.py'
        Get-File 'https://bootstrap.pypa.io/get-pip.py' $gp 'get-pip'
        if ((Run $Exe @($gp, '--no-warn-script-location', '--disable-pip-version-check', '--no-cache-dir', '-q')) -ne 0) { throw 'pip could not be installed' }
        Log '    done'
    } else {
        Log '2/3  pip is already there'
    }

    Log '3/3  numpy, OpenCV, ONNX Runtime (CPU) (PyPI), about 60 MB ...'
    $pipArgs = @('-m', 'pip', 'install', '--no-warn-script-location', '--disable-pip-version-check',
                 '--progress-bar', 'off', '-q', '--no-cache-dir', '--upgrade')
    if (-not $fresh) {
        $pipArgs += '--force-reinstall'                    # Python was there but did not work: repair
        # onnxruntime and the old GPU package onnxruntime-directml are the same module: never both
        Run $Exe @('-m', 'pip', 'uninstall', '-y', '-q', 'onnxruntime', 'onnxruntime-directml') | Out-Null
    }
    if ((Run $Exe ($pipArgs + @('numpy', 'opencv-python-headless', 'onnxruntime==1.24.4', 'msvc-runtime'))) -ne 0) {
        throw 'the packages could not be installed'
    }

    $code = Run $Exe @('-c', "import numpy, cv2, onnxruntime as o; print('numpy', numpy.__version__, '| OpenCV', cv2.__version__, '| ONNX Runtime', o.__version__)")
    if ($code -ne 0) {
        Log ''
        Log 'The packages are installed but do not load. Click "Try again"; if it still fails,'
        Log 'install the Microsoft Visual C++ Redistributable (x64) and try again:'
        Log '  https://aka.ms/vs/17/release/vc_redist.x64.exe'
        exit 1
    }
    Log ''
    Log 'Done.'
    exit 0
}
catch {
    Log ''
    Log "ERROR: $($_.Exception.Message)"
    Log 'Check the internet connection (or proxy) and click "Try again".'
    exit 1
}
finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
