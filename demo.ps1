param([switch]$Stop)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $project = @('compose','-p','support-recruiter','-f','docker-compose.yml','-f','compose.demo.yml')
    if ($Stop) {
        & docker @project down
        if ($LASTEXITCODE -ne 0) { throw 'Could not stop demo' }
        return
    }
    & docker @project up -d --build ui
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and check the build output above.' }
    $url = 'http://127.0.0.1:8501'
    for ($i=0; $i -lt 60; $i++) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri "$url/_stcore/health" -TimeoutSec 4
        } catch { Start-Sleep 2; continue }
        if ($r.StatusCode -eq 200) {
            Write-Host "Demo UI ready at $url"
            Start-Process $url
            return
        }
        Start-Sleep 2
    }
    & docker @project logs --tail 25 ui agent-service rag-service
    throw 'UI health check timed out'
} finally {
    Pop-Location
}
