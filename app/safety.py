"""Command safety classifier (§6).

Allowlist over blocklist: a command is safe only if its binary is a known
read-only tool AND it contains no shell chaining/redirection we can't vouch
for. Everything else requires confirmation. Default to confirmation when
unsure.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

# Read-only-ish binaries we can vouch for on their own.
ALLOWLIST = {
    "ls", "pwd", "echo", "printf", "cat", "head", "tail", "wc", "date",
    "whoami", "uname", "df", "free", "uptime", "hostname", "id", "which",
    "type", "stat", "file", "grep", "rg", "dirname", "basename", "realpath",
    "true", "false",
}

# Explicitly destructive or opaque — always confirm, even if allowlisted-looking.
DESTRUCTIVE = {
    "rm", "rmdir", "dd", "mkfs", "shred", "shutdown", "reboot", "poweroff",
    "halt", "sudo", "su", "doas", "curl", "wget", "chmod", "chown", "chgrp",
    "kill", "killall", "pkill", "mount", "umount", "fdisk", "parted", "apt",
    "apt-get", "dnf", "yum", "pacman", "brew", "pip", "pip3", "npm", "yarn",
    "git", "truncate", "tee", "eval", "exec", "python", "python3", "perl",
    "ruby", "node", "bash", "sh", "zsh", "base64",
}

# Pipes, chaining, redirection, command substitution, newlines.
_SHELL_OPS = re.compile(r"[|&;`><]|\$\(|\n")


@dataclass
class Verdict:
    needs_confirmation: bool
    reason: str


def _confirm(reason: str) -> Verdict:
    return Verdict(True, reason)


def classify_command(cmd: str) -> Verdict:
    if not cmd or not cmd.strip():
        return _confirm("empty command")
    if _SHELL_OPS.search(cmd):
        return _confirm("pipes/redirection/substitution can't be statically vouched for")
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return _confirm("unparseable command")
    if not argv:
        return _confirm("empty command")
    binary = argv[0].rsplit("/", 1)[-1]
    if binary in DESTRUCTIVE:
        return _confirm(f"'{binary}' is destructive or opaque")
    if binary in ALLOWLIST:
        return Verdict(False, "read-only allowlisted command")
    return _confirm(f"'{binary}' is not on the read-only allowlist")
