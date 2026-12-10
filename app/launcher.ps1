# WLRS AERO launcher (started by WLRS_AERO.bat and labeling\WLRS_LABEL.bat).
# - The program's own Python is ready  -> start the server (app\wlrs_server.py: viewer + Predict;
#   labeling\label_server.py: the labelling program).
# - Not ready (first start / broken)   -> serve a "first start" page with an "Install" button
#   from this script (PowerShell is in every Windows), run setup_python.ps1 on click,
#   then hand the same port over to the server; the page reloads itself.
param(
    [string]$Root = '',            # default: the data folder chosen last time in the viewer (app\settings.json)
    [int]$Port = 0,
    [switch]$NoBrowser,
    [string]$SetupScript = '',     # for testing only
    [string]$Server = 'app\wlrs_server.py'   # relative to the program folder; labeling\label_server.py for WLRS_LABEL.bat
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
# Python's output reaches this window through a pipe, in the ANSI code page unless told otherwise:
# a path with Cyrillic letters (C:\Users\Иван\...) would stop the server on an English Windows
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$App  = $PSScriptRoot                       # ...\WLRS_AERO\app
$Base = Split-Path $App -Parent             # ...\WLRS_AERO (the program folder)
$Py   = Join-Path $Base 'python\python.exe'
if (-not [IO.Path]::IsPathRooted($Server)) { $Server = Join-Path $Base $Server }
if (-not (Test-Path -LiteralPath $Server)) { throw "Server script not found: $Server" }
if (-not $SetupScript) { $SetupScript = Join-Path $App 'setup_python.ps1' }
# a folder dragged onto the .bat or typed as "E:\" / "E:\my data\" arrives with a stray quote or a
# trailing backslash, which Windows PowerShell would pass on to Python as an escaped quote
$Root = $Root.Trim().Trim('"').TrimEnd('\')
if ($Root -match '^[A-Za-z]:$') { $Root += '\' }
if (-not $Root) {                # the folder chosen last time (viewer: Day list -> Choose data folder...)
    $Root = 'D:\WLRS\CompositionSurveys'
    try {
        $r = (Get-Content -LiteralPath (Join-Path $App 'settings.json') -Raw -Encoding UTF8 | ConvertFrom-Json).root
        if ($r -and (Test-Path -LiteralPath $r -PathType Container)) { $Root = $r }
    } catch { }
}

function Test-Python {
    if (-not (Test-Path -LiteralPath $Py)) { return $false }   # literal: the folder name may hold [ ]
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    # the CPU package "onnxruntime" must be there: an old folder with the GPU package
    # (onnxruntime-directml) fails here, and the setup replaces it
    & $Py -c "import numpy, cv2, onnxruntime, importlib.metadata as m; m.version('onnxruntime')" 2>$null | Out-Null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    return $ok
}

function Get-FreePort {
    foreach ($p in 8770..8799) {
        $t = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, $p)
        try { $t.Start(); $t.Stop(); return $p } catch { }
    }
    throw 'No free port in 8770-8799'
}

function Start-Viewer([int]$P, [bool]$Browser) {
    $a = @('-u', $Server, $Root, '--port', "$P")
    if (-not $Browser) { $a += '--no-browser' }
    & $Py @a
    exit $LASTEXITCODE
}

if (-not $Port) { $Port = Get-FreePort }
$Url = "http://127.0.0.1:$Port/"

if (Test-Python) { Start-Viewer $Port (-not $NoBrowser) }

# ----------------------------------------------------------------------------- first start page
Write-Host '======================================================================'
Write-Host " WLRS AERO first start: open $Url"
Write-Host ' and click "Install components". Keep this window open.'
Write-Host '======================================================================'

$Log = Join-Path $env:TEMP ('wlrs_setup_{0}.log' -f $PID)
$proc = $null

function Send-Bytes($s, [int]$code, [string]$ctype, [byte[]]$body) {
    $h = "HTTP/1.1 $code X`r`nContent-Type: $ctype`r`nContent-Length: $($body.Length)`r`nCache-Control: no-store`r`nConnection: close`r`n`r`n"
    $hb = [Text.Encoding]::ASCII.GetBytes($h)
    $s.Write($hb, 0, $hb.Length); $s.Write($body, 0, $body.Length); $s.Flush()
}
function Send-Json($s, $obj, [int]$code = 200) {
    Send-Bytes $s $code 'application/json; charset=utf-8' ([Text.Encoding]::UTF8.GetBytes(($obj | ConvertTo-Json -Compress)))
}
function Get-SetupStatus {
    $text = ''
    if (Test-Path $Log) { $text = [IO.File]::ReadAllText($Log, [Text.Encoding]::UTF8) }
    if ($null -eq $proc) { return @{ started = $false; running = $false; ok = $false; log = $text } }
    if (-not $proc.HasExited) { return @{ started = $true; running = $true; ok = $false; log = $text } }
    $ok = ($proc.ExitCode -eq 0) -and (Test-Python)
    return @{ started = $true; running = $false; ok = $ok; log = $text }
}

$tl = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, $Port)
$tl.Start()
if (-not $NoBrowser) {
    try { Start-Process $Url } catch { Write-Host " (no browser opened by itself: open $Url in Edge or Chrome)" }
}
$handOver = $false
while (-not $handOver) {
    $c = $tl.AcceptTcpClient()
    try {
        $c.ReceiveTimeout = 2000
        $ns = $c.GetStream()
        $r = New-Object IO.StreamReader($ns, [Text.Encoding]::ASCII, $false, 4096, $true)
        $line = $r.ReadLine()
        if (-not $line) { continue }
        $parts = $line.Split(' ')
        $method = $parts[0]; $path = ($parts[1] -split '\?')[0]
        $len = 0; $origin = ''; $hostHdr = ''
        while ($h = $r.ReadLine()) {
            if ($h -match '^Content-Length:\s*(\d+)') { $len = [int]$Matches[1] }
            elseif ($h -match '^Origin:\s*(.+)$') { $origin = $Matches[1].Trim() }
            elseif ($h -match '^Host:\s*(.+)$') { $hostHdr = $Matches[1].Trim() }
        }
        if ($len -gt 0) { $buf = New-Object char[] $len; [void]$r.ReadBlock($buf, 0, $len) }

        if ($method -eq 'GET' -and ($path -eq '/' -or $path -eq '/viewer.html')) {
            Send-Bytes $ns 200 'text/html; charset=utf-8' ([IO.File]::ReadAllBytes((Join-Path $App 'viewer.html')))
        }
        elseif ($method -eq 'GET' -and $path -eq '/api/info') {
            Send-Json $ns @{ setup = $true; root = $Root }
        }
        elseif ($method -eq 'GET' -and $path -eq '/api/setup/status') {
            $st = Get-SetupStatus
            Send-Json $ns $st
            if ($st.ok) { $handOver = $true }       # the page now waits for the real server
        }
        elseif ($method -eq 'POST' -and $path -eq '/api/setup') {
            # only the page served from here may start the setup (no cross-site requests)
            if ($origin -and ($origin -replace '^https?://', '') -ne $hostHdr) { Send-Json $ns @{ error = 'forbidden' } 403 }
            elseif ($proc -and -not $proc.HasExited) { Send-Json $ns @{ ok = $true } }
            else {
                Remove-Item $Log -ErrorAction SilentlyContinue
                $proc = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList @(
                    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$SetupScript`"", '-LogFile', "`"$Log`"")
                $null = $proc.Handle                   # keeps ExitCode readable later
                Write-Host ' installing...'
                Send-Json $ns @{ ok = $true }
            }
        }
        else { Send-Json $ns @{ error = 'not found' } 404 }
    }
    catch { }   # browser preconnects, timeouts, closed tabs
    finally { $c.Close() }
}
$tl.Stop()
Remove-Item $Log -ErrorAction SilentlyContinue
Write-Host ' components installed, starting the program...'
Start-Viewer $Port $false
