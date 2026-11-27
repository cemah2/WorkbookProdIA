"""Tests of P01.14 (modules/P01_homelab/katas/ssh_config.py)."""

import shutil
import subprocess

import pytest

EXPECTED_DEV = (
    "Host dev\n"
    "    HostName 192.168.1.50\n"
    "    User alice\n"
    "    Port 22\n"
    "    IdentityFile ~/.ssh/id_ed25519\n"
)


def test_ssh_config_block_default_values(kata):
    m = kata("ssh_config")
    result = m.ssh_config_block("dev", "192.168.1.50", "alice")
    assert result == EXPECTED_DEV, (
        f"attendu exactement {EXPECTED_DEV!r}, obtenu {result!r} "
        "(ordre des lignes, quatre espaces, saut de ligne final)"
    )


def test_ssh_config_block_with_port_key_and_forwards(kata):
    m = kata("ssh_config")
    result = m.ssh_config_block(
        "dev",
        "dev.home.arpa",
        "alice",
        identity_file="~/.ssh/homelab",
        port=2222,
        local_forwards=[(8888, "localhost", 8888), (5000, "127.0.0.1", 5000)],
    )
    expected = (
        "Host dev\n"
        "    HostName dev.home.arpa\n"
        "    User alice\n"
        "    Port 2222\n"
        "    IdentityFile ~/.ssh/homelab\n"
        "    LocalForward 8888 localhost:8888\n"
        "    LocalForward 5000 127.0.0.1:5000\n"
    )
    assert result == expected, f"attendu {expected!r}, obtenu {result!r}"


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"alias": ""}, id="empty-alias"),
        pytest.param({"alias": "my dev"}, id="space-in-alias"),
        pytest.param({"alias": "dev*"}, id="wildcard-in-alias"),
        pytest.param({"hostname": "192.168.1.50 "}, id="space-in-hostname"),
        pytest.param({"user": ""}, id="empty-user"),
        pytest.param({"port": 0}, id="port-0"),
        pytest.param({"port": 70000}, id="port-too-big"),
        pytest.param({"identity_file": "~/.ssh/ma cle"}, id="space-in-identity-file"),
        pytest.param({"local_forwards": [(8888, "localhost", 0)]}, id="bad-forward-port"),
    ],
)
def test_ssh_config_block_rejects_invalid_arguments(kata, expect_error, kwargs):
    m = kata("ssh_config")
    arguments = {"alias": "dev", "hostname": "192.168.1.50", "user": "alice"} | kwargs
    expect_error(ValueError, lambda: m.ssh_config_block(**arguments), f"arguments {kwargs}")


def test_openssh_understands_the_block(kata, tmp_path):
    """The oracle: the real SSH client reads the block (`ssh -G` prints the resolved options)."""
    if shutil.which("ssh") is None:
        pytest.skip("client OpenSSH absent (sudo apt install openssh-client)")
    m = kata("ssh_config")
    config = tmp_path / "config"
    config.write_text(
        m.ssh_config_block(
            "dev", "192.168.1.50", "alice", port=2222, local_forwards=[(8888, "localhost", 8888)]
        )
    )
    out = subprocess.run(
        ["ssh", "-G", "-F", str(config), "dev"], capture_output=True, text=True, check=True
    ).stdout
    options = {}
    for line in out.splitlines():
        key, _, value = line.partition(" ")
        options.setdefault(key, value)
    for key, expected in [("hostname", "192.168.1.50"), ("user", "alice"), ("port", "2222")]:
        assert options.get(key) == expected, (
            f"ssh -G lit {key} = {options.get(key)!r}, attendu {expected!r}"
        )
    assert options.get("localforward") == "8888 [localhost]:8888", (
        f"ssh -G lit localforward = {options.get('localforward')!r}, "
        "attendu '8888 [localhost]:8888'"
    )
