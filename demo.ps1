param([switch]$Share, [switch]$Stop)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$project = @('compose','-p','support-recruiter','-f','docker-compose.yml','-f','compose.demo.yml')
function Invoke-DemoCompose {
    & docker @project @args
    if ($LASTEXITCODE -ne 0) { throw 'Docker Compose failed. Check Docker Desktop and the logs above.' }
}
$env:DEMO_HASH = 'disabled'
if ($Stop) {
    Invoke-DemoCompose --profile share down
    exit
}
$bytes = New-Object byte[] 24
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$rng.Dispose()
$password = [Convert]::ToBase64String($bytes)
$hash = $password | docker run --rm -i --entrypoint sh caddy:2-alpine -c 'tr -d [:space:] | caddy hash-password'
if ($LASTEXITCODE -ne 0 -or $hash -notmatch '^\$2[aby]\$') { throw 'Could not hash password' }
$env:DEMO_HASH = $hash.Trim()
Invoke-DemoCompose --profile share rm -sf tunnel
Invoke-DemoCompose up -d --build gate
$url = 'http://127.0.0.1:8787/_stcore/health'
$token = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("guest:$password"))
$ready = $false
for ($i=0; $i -lt 30; $i++) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri $url -Headers @{Authorization="Basic $token"} -TimeoutSec 4
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { Start-Sleep 2 }
}
if (!$ready) { throw 'Authenticated health check failed. Tunnel remains closed.' }
try {
    Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 5 | Out-Null
    throw 'Anonymous access permitted'
} catch {
    if ([int]$_.Exception.Response.StatusCode -ne 401) { throw 'Expected 401. Tunnel remains closed.' }
}
Write-Host "Local UI http://127.0.0.1:8787  User guest  Password $password"
if ($Share) {
    Write-Host 'Share only the HTTPS trycloudflare.com URL. Ctrl+C stops sharing.'
    Invoke-DemoCompose --profile share up --no-deps tunnel
}
