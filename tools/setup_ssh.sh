#!/usr/bin/env bash
# Configure git to push/pull over SSH on machines without an OpenSSH client.
# Usage: bash tools/setup_ssh.sh /path/to/private_key [key_name]
# The key is copied (mode 600) to ~/.ssh/<key_name> and never enters the repository.
set -euo pipefail
KEY_SRC="${1:?usage: bash tools/setup_ssh.sh /path/to/private_key [key_name]}"
KEY_NAME="${2:-id_rsa_mini_xtract}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -c "import paramiko" 2>/dev/null || pip3 install --quiet paramiko

mkdir -p ~/.ssh && chmod 700 ~/.ssh
cp "$KEY_SRC" ~/.ssh/"$KEY_NAME" && chmod 600 ~/.ssh/"$KEY_NAME"

# Pin GitHub's host keys (verified fingerprints) unless already present.
if ! grep -q "^github.com " ~/.ssh/known_hosts 2>/dev/null; then
  python3 - "$KEY_NAME" <<'EOF'
import base64, hashlib, os, socket, sys
import paramiko
key_name = sys.argv[1]
t = paramiko.Transport(socket.create_connection(("github.com", 22), timeout=20))
t.start_client(timeout=20)
key = t.get_remote_server_key(); t.close()
fp = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
# https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints
PUBLISHED = {
    "SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s",          # RSA
    "SHA256:p2QAMXNIC1TJYWeIOttrVc98/R1BUFWu3/LiyKgUfQM",          # ECDSA
    "SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU",          # Ed25519
}
if fp not in PUBLISHED:
    sys.exit(f"GitHub host key fingerprint {fp} does not match the published fingerprints — refusing to trust it")
with open(os.path.expanduser("~/.ssh/known_hosts"), "a") as f:
    f.write(f"github.com {key.get_name()} {key.get_base64()}\n")
print("pinned github.com host key", key.get_name(), fp)
EOF
fi

chmod +x "$HERE/git_ssh.py"
git config --global core.sshCommand "$HERE/git_ssh.py"
echo "git core.sshCommand = $(git config --global core.sshCommand)"
echo "test with: git ls-remote git@github.com:pale-john1960/mini-xtract.git"
