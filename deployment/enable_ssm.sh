#!/bin/bash
set -euo pipefail

# EC2 runs this script as root on the first boot. Use the existing service
# if the image already has the Debian package, so only one agent runs.
if systemctl cat amazon-ssm-agent.service >/dev/null 2>&1; then
    systemctl enable --now amazon-ssm-agent.service
else
    # Ubuntu 24.04 uses the Snap package for AWS's documented installation.
    if ! snap list amazon-ssm-agent >/dev/null 2>&1; then
        snap install amazon-ssm-agent --classic
    fi
    snap start --enable amazon-ssm-agent
fi
