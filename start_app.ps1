<#
.SYNOPSIS
    Startup script for Multimodal Fashion Product Search
    Can be used with Windows Task Scheduler to auto-start on system boot

.DESCRIPTION
    This script checks if Docker is running, starts it if needed,
    then starts the application using docker-compose.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectPath = "C:\Users\Krishnamoorthy\Desktop\E-Commerce-Multimodel-Product-Search"
Set-Location $ProjectPath

Write-Host "Starting Multimodal Fashion Product Search..." -ForegroundColor Green

# Check if Docker is running
try {
    docker info | Out-Null
    Write-Host "Docker is running." -ForegroundColor Cyan
}
catch {
    Write-Warning "Docker is not running. Attempting to start Docker Desktop..."
    $DockerDesktopPath = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (Test-Path $DockerDesktopPath) {
        Start-Process $DockerDesktopPath
        Write-Host "Waiting for Docker to start..." -ForegroundColor Yellow
        Start-Sleep -Seconds 30
    }
    else {
        Write-Error "Docker Desktop not found at $DockerDesktopPath"
        exit 1
    }
}

# Start the application using docker-compose
Write-Host "Starting containers..." -ForegroundColor Cyan
docker-compose up -d

# Wait for container to be healthy
Write-Host "Waiting for container to be healthy..." -ForegroundColor Yellow
Start-Sleep -Seconds 15

# Show container status
docker-compose ps

Write-Host "`nApplication started successfully!" -ForegroundColor Green
Write-Host "Access it at: http://localhost:7860" -ForegroundColor Cyan
Write-Host "`nTo view logs: docker-compose logs -f" -ForegroundColor Gray
Write-Host "To stop: docker-compose down" -ForegroundColor Gray