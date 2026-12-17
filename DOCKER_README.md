# Docker Setup for Multimodal Fashion Product Search

## Quick Start

### Prerequisites
- Docker Desktop installed and running
- Docker Compose (included with Docker Desktop)

### Build and Run

```bash
# Build the image
docker-compose build

# Start the application (detached mode)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the application
docker-compose down
```

### Access the Application
Open your browser to: **http://localhost:7860**

---

## Auto-Start on System Boot (Windows)

### Method 1: Windows Task Scheduler (Recommended)

1. Open **Task Scheduler** (type "Task Scheduler" in Start menu)
2. Click **Create Task** on the right
3. **General** tab:
   - Name: `Multimodal Fashion Search AutoStart`
   - Check "Run with highest privileges"
   - Configure for: Windows 10/11
4. **Triggers** tab:
   - New → Begin the task: **At startup**
   - Delay task for: **2 minutes** (gives Docker time to start)
5. **Actions** tab:
   - New → Action: Start a program
   - Program: `powershell.exe`
   - Arguments: `-ExecutionPolicy Bypass -File "C:\Users\Krishnamoorthy\Desktop\E-Commerce-Multimodel-Product-Search\start_app.ps1"`
   - Start in: `C:\Users\Krishnamoorthy\Desktop\E-Commerce-Multimodel-Product-Search`
6. **Conditions** tab:
   - Uncheck "Start only if network is available" (optional, but helps)
7. **Settings** tab:
   - Check "Allow task to be run on demand"
   - Check "Run task as soon as possible after a scheduled start is missed"

### Method 2: Using the XML Import

```powershell
# Import the task directly (run as Administrator)
schtasks /create /xml "C:\Users\Krishnamoorthy\Desktop\E-Commerce-Multimodel-Product-Search\auto_start_task.xml" /tn "Multimodal Fashion Search AutoStart"
```

### Method 3: Startup Folder (Simpler but less robust)

1. Press `Win + R`, type `shell:startup`
2. Create a shortcut to `start_app.bat` in that folder

---

## Data Persistence

The following directories are mounted as volumes to persist data:

| Host Path | Container Path | Purpose |
|-----------|---------------|---------|
| `./data` | `/app/data` | Product images, embeddings, metadata |
| `./models` | `/app/models` | Fine-tuned model checkpoints |
| `./logs` | `/app/logs` | Application logs |

**Important**: Place your data files in `./data/` and model checkpoints in `./models/clip-fashion/` before starting.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GRADIO_SERVER_NAME` | `0.0.0.0` | Server bind address |
| `GRADIO_SERVER_PORT` | `7860` | Server port |
| `PYTHONUNBUFFERED` | `1` | Unbuffered Python output |

### Resource Limits

The docker-compose.yml includes memory limits:
- **Limit**: 4GB
- **Reservation**: 2GB

Adjust in `docker-compose.yml` under `deploy.resources` if needed.

---

## Production Deployment

### With Nginx Reverse Proxy

1. Uncomment the `nginx` service in `docker-compose.yml`
2. Create `nginx.conf`:

```nginx
events {
    worker_connections 1024;
}

http {
    upstream app {
        server app:7860;
    }

    server {
        listen 80;
        server_name your-domain.com;

        location / {
            proxy_pass http://app;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # WebSocket support for Gradio
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection "upgrade";
            
            # Increase timeout for model loading
            proxy_read_timeout 300s;
            proxy_send_timeout 300s;
        }
    }
}
```

3. Run: `docker-compose up -d`

### SSL/TLS with Let's Encrypt

Add certbot to the nginx service or use a separate container for automatic SSL certificates.

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker-compose logs app

# Check if ports are in use
netstat -ano | findstr :7860

# Rebuild from scratch
docker-compose down
docker-compose build --no-cache
docker-compose up -d
```

### Out of Memory

- Increase memory limit in docker-compose.yml
- Or reduce batch size in the application config

### Model Files Not Found

Ensure your fine-tuned model is at:
```
./models/clip-fashion/best.pt
```

### Data Files Not Found

Ensure your data structure:
```
./data/
├── images/
│   └── *.jpg
├── embeddings/
│   ├── base_emb.npy
│   ├── base_ids.npy
│   ├── ft_emb.npy
│   └── ft_ids.npy
└── metadata/
    └── styles.csv
```

---

## Useful Commands

```bash
# View running containers
docker-compose ps

# Follow logs in real-time
docker-compose logs -f app

# Restart only the app
docker-compose restart app

# Update and rebuild
git pull
docker-compose build --no-cache
docker-compose up -d

# Clean up everything
docker-compose down -v
docker system prune -a

# Execute command in running container
docker-compose exec app bash

# Check container health
docker inspect --format='{{.State.Health.Status}}' multimodal-fashion-search
```

---

## File Structure

```
.
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Service orchestration
├── .dockerignore           # Files to exclude from build
├── start_app.bat           # Windows batch startup script
├── start_app.ps1           # PowerShell startup script
├── auto_start_task.xml     # Task Scheduler import file
├── DOCKER_README.md        # This file
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project configuration
├── app/
│   └── app.py              # Main Gradio application
├── src/                    # Source code
├── data/                   # Data directory (mount as volume)
└── models/                 # Models directory (mount as volume)
```