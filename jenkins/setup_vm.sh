#!/bin/bash
# Run once on a fresh Ubuntu 22.04/24.04 EC2 VM (>= 4 GB RAM, e.g. t3.medium) as a sudo-capable user:
#   bash setup_vm.sh
# Installs Docker, Java 21, Jenkins, git, python3 + Kaggle CLI. Security group must allow 22, 8080 and 8000.
set -euo pipefail

sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git python3 python3-pip python3-venv fontconfig openjdk-21-jre

# Docker
curl -fsSL https://get.docker.com | sudo sh

# Jenkins (official apt repo)
sudo mkdir -p /etc/apt/keyrings
sudo curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /etc/apt/keyrings/jenkins-keyring.asc
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list >/dev/null
sudo apt-get update
sudo apt-get install -y jenkins

# Kaggle CLI available to every user (Jenkins runs as user "jenkins")
sudo python3 -m venv /opt/kaggle-venv
sudo /opt/kaggle-venv/bin/pip install --quiet kaggle six   # kaggle 2.2.5 imports six without declaring it
sudo ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

# Let Jenkins use Docker, then restart it
sudo usermod -aG docker jenkins
sudo systemctl enable --now docker jenkins
sudo systemctl restart jenkins

echo "Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
echo "Open http://<public-ip>:8080 ; then start the app container (see README step 4)."
