# AWS EC2 Deployment Guide

## Prerequisites

1. **AWS Account** with EC2 access
2. **Docker Hub Account** (free tier works)
3. **GitHub Repository** with your code

## Step 1: Launch EC2 Instance

1. Go to AWS Console → EC2 → Launch Instance
2. Choose:
   - **AMI**: Ubuntu Server 22.04 LTS
   - **Instance Type**: t2.micro (free tier) or t2.small
   - **Key Pair**: Create or use existing (download the .pem file!)
   - **Security Group**: Allow ports 22, 80, 443, 5000

3. Launch and note your **Public IPv4 address**

## Step 2: Configure GitHub Secrets

Go to your GitHub repository → Settings → Secrets and variables → Actions

Add these secrets:

| Secret Name | Value |
|-------------|-------|
| `EC2_HOST` | Your EC2 public IP (e.g., `3.123.45.67`) |
| `EC2_SSH_KEY` | Contents of your .pem file |
| `DOCKER_USERNAME` | Your Docker Hub username |
| `DOCKER_PASSWORD` | Your Docker Hub password or access token |
| `SECRET_KEY` | A secure random string (use `openssl rand -hex 32`) |
| `DATABASE_URL` | `sqlite:///expense_tracker.db` (or your PostgreSQL URL) |

## Step 3: Initial EC2 Setup

SSH into your EC2 instance and run the setup script:

```bash
# Connect to EC2
ssh -i your-key.pem ubuntu@YOUR_EC2_IP

# Download and run setup script
curl -O https://raw.githubusercontent.com/YOUR_USERNAME/ai-expense-tracker/main/scripts/ec2-setup.sh
chmod +x ec2-setup.sh
./ec2-setup.sh

# Log out and back in for docker group changes
exit
ssh -i your-key.pem ubuntu@YOUR_EC2_IP
```

## Step 4: Deploy

Push to the `main` branch to trigger automatic deployment:

```bash
git add .
git commit -m "Add CI/CD deployment"
git push origin main
```

The GitHub Actions workflow will:
1. Build the Docker image
2. Push to Docker Hub
3. SSH into EC2 and deploy

## Step 5: Verify Deployment

```bash
# Check running containers
docker ps

# View logs
docker logs expense-tracker

# Health check
curl http://YOUR_EC2_IP:5000/api/health
```

## Manual Deployment (if needed)

```bash
# On EC2
cd ~/expense-tracker

# Create .env file
cat > .env << EOF
SECRET_KEY=your-secret-key
DATABASE_URL=sqlite:///expense_tracker.db
FLASK_ENV=production
EOF

# Pull and run
docker pull YOUR_DOCKER_USERNAME/expense-tracker:latest
docker stop expense-tracker 2>/dev/null || true
docker rm expense-tracker 2>/dev/null || true
docker run -d \
  --name expense-tracker \
  --restart unless-stopped \
  -p 5000:5000 \
  -v ~/expense-tracker/logs:/app/logs \
  -v ~/expense-tracker/data:/app/data \
  --env-file .env \
  YOUR_DOCKER_USERNAME/expense-tracker:latest
```

## Troubleshooting

### Container not starting
```bash
docker logs expense-tracker
```

### Port already in use
```bash
sudo lsof -i :5000
docker stop expense-tracker
```

### Database issues
```bash
docker exec -it expense-tracker python -c "from src.database import init_db; init_db()"
```

## HTTPS with Let's Encrypt (Optional)

```bash
# Install certbot
sudo snap install --classic certbot
sudo ln -s /snap/bin/certbot /usr/bin/certbot

# Get certificate (replace YOUR_DOMAIN)
sudo certbot certonly --standalone -d YOUR_DOMAIN

# Update nginx config to use SSL
```

## Mobile App Configuration

Update your mobile app's API base URL to:
- Development: `http://YOUR_EC2_IP:5000`
- Production: `https://YOUR_DOMAIN`
