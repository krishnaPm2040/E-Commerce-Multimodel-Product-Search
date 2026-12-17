@echo off
REM Startup script for Multimodal Fashion Product Search
REM This can be used with Windows Task Scheduler to auto-start on system boot

cd /d "C:\Users\Krishnamoorthy\Desktop\E-Commerce-Multimodel-Product-Search"

REM Check if Docker is running
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo Docker is not running. Starting Docker Desktop...
    start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    REM Wait for Docker to start
    timeout /t 30 /nobreak >nul
)

REM Start the application using docker-compose
echo Starting Multimodal Fashion Product Search...
docker-compose up -d

REM Check if container is healthy
echo Waiting for container to be healthy...
timeout /t 10 /nobreak >nul

docker-compose ps

echo.
echo Application started successfully!
echo Access it at: http://localhost:7860
echo.
echo To view logs: docker-compose logs -f
echo To stop: docker-compose down