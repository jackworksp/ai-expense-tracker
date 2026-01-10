#!/bin/bash
# EC2 Setup Script for AI Expense Tracker
# Run this script on a fresh Ubuntu 22.04 EC2 instance

set -e

echo "============================================"
echo "🚀 AI Expense Tracker - EC2 Setup Script"
echo "============================================"

# Update system
echo "📦 Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# Install Docker
echo "🐳 Installing Docker..."
sudo apt-get install -y apt-transport-https ca-certificates curl software-properties-common
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

# Add current user to docker group
sudo usermod -aG docker $USER

# Start Docker
sudo systemctl start docker
sudo systemctl enable docker

# Create application directory
echo "📁 Creating application directory..."
mkdir -p ~/expense-tracker
mkdir -p ~/expense-tracker/logs
mkdir -p ~/expense-tracker/data

# Install Docker Compose (standalone)
echo "📦 Installing Docker Compose..."
DOCKER_COMPOSE_VERSION="v2.24.0"
sudo curl -L "https://github.com/docker/compose/releases/download/${DOCKER_COMPOSE_VERSION}/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Create environment file template
echo "📝 Creating environment template..."
cat > ~/expense-tracker/.env.example << 'EOF'
# Application Configuration
SECRET_KEY=your-super-secret-key-change-this
DATABASE_URL=sqlite:///expense_tracker.db
FLASK_ENV=production

# Docker Hub credentials (for CI/CD)
DOCKER_USERNAME=your-docker-username
DOCKER_IMAGE=expense-tracker
EOF

# Configure firewall
echo "🔥 Configuring firewall..."
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 5000/tcp
sudo ufw --force enable

# Create systemd service for auto-restart
echo "⚙️ Creating systemd service..."
sudo tee /etc/systemd/system/expense-tracker.service << 'EOF'
[Unit]
Description=AI Expense Tracker
After=docker.service
Requires=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
WorkingDirectory=/home/ubuntu/expense-tracker
ExecStart=/usr/bin/docker start expense-tracker
ExecStop=/usr/bin/docker stop expense-tracker

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable expense-tracker

echo ""
echo "============================================"
echo "✅ EC2 Setup Complete!"
echo "============================================"
echo ""
echo "📋 Next Steps:"
echo "1. Log out and log back in (for docker group)"
echo "2. Copy your .env file to ~/expense-tracker/.env"
echo "3. Pull and run your Docker container:"
echo ""
echo "   docker pull YOUR_DOCKER_USERNAME/expense-tracker:latest"
echo "   docker run -d \\"
echo "     --name expense-tracker \\"
echo "     --restart unless-stopped \\"
echo "     -p 5000:5000 \\"
echo "     -v ~/expense-tracker/logs:/app/logs \\"
echo "     -v ~/expense-tracker/data:/app/data \\"
echo "     --env-file ~/expense-tracker/.env \\"
echo "     YOUR_DOCKER_USERNAME/expense-tracker:latest"
echo ""
echo "4. Access your app at http://YOUR_EC2_IP:5000"
echo ""
echo "🔐 GitHub Secrets to configure:"
echo "   - EC2_HOST: Your EC2 public IP or domain"
echo "   - EC2_SSH_KEY: Your EC2 private key (PEM content)"
echo "   - DOCKER_USERNAME: Your Docker Hub username"
echo "   - DOCKER_PASSWORD: Your Docker Hub password/token"
echo "   - SECRET_KEY: A secure random string for JWT"
echo "   - DATABASE_URL: Database connection string"
echo ""
