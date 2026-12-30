#!/usr/bin/env python3
"""`ssh` replacement for git-over-SSH using Paramiko.

Useful on sandboxes that have no OpenSSH client (and no root). No secrets live here:
the private key stays outside the repo at ~/.ssh/<name> (mode 600).

Setup:   bash tools/setup_ssh.sh /path/to/private_key
Then:    git push / git pull work normally (core.sshCommand points at this file).
"""
import os
import select
import sys

import paramiko

args = sys.argv[1:]
port = 22
i = 0
while i < len(args):
    a = args[i]
    if a == "-p":
        port = int(args[i + 1])
        i += 2
    elif a == "-o":
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        break
dest, cmd = args[i], " ".join(args[i + 1:])
user, _, host = dest.rpartition("@")
user = user or "git"

key = os.path.expanduser(os.environ.get("GIT_SSH_KEY", "~/.ssh/id_rsa_mini_xtract"))
known_hosts = os.path.expanduser("~/.ssh/known_hosts")

client = paramiko.SSHClient()
if os.path.exists(known_hosts):
    client.load_host_keys(known_hosts)
client.set_missing_host_key_policy(paramiko.RejectPolicy())
client.connect(
    host, port=port, username=user, key_filename=key,
    allow_agent=False, look_for_keys=False,
    timeout=30, banner_timeout=30, auth_timeout=30,
)

chan = client.get_transport().open_session()
chan.exec_command(cmd)
chan.settimeout(0.0)

stdin, stdout, stderr = sys.stdin.buffer, sys.stdout.buffer, sys.stderr.buffer
eof = False
pending = b""
CHUNK = 1 << 15
while True:
    rlist = [chan] + ([] if eof else [stdin])
    r, _, _ = select.select(rlist, [], [], 0.5)
    # always drain the channel first (the server blocks on progress output otherwise)
    got_data = False
    if chan in r:
        try:
            data = chan.recv(1 << 16)
        except OSError:
            data = b""
        if data:
            stdout.write(data)
            stdout.flush()
            got_data = True
    while chan.recv_stderr_ready():
        data = chan.recv_stderr(1 << 16)
        if not data:
            break
        stderr.write(data)
        stderr.flush()
    # push pending bytes while the remote window allows
    while pending and chan.send_window_size > 0:
        n = chan.send(pending[:CHUNK])
        pending = pending[n:]
        if n == 0:
            break
    if not eof and not pending and stdin in r:
        data = stdin.read1(CHUNK) if hasattr(stdin, "read1") else os.read(stdin.fileno(), CHUNK)
        if data:
            pending += data
        else:
            eof = True
    if eof and not pending and not chan.eof_sent:
        chan.shutdown_write()
    if chan.exit_status_ready() and chan.eof_received and not chan.recv_ready():
        break

rc = chan.recv_exit_status()
client.close()
sys.exit(rc)
