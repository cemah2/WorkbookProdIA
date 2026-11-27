"""P01 · Writing a block of ~/.ssh/config: reference implementation."""

from __future__ import annotations


def _check_word(name: str, value: str) -> None:
    """A non-empty string without whitespace."""
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError(f"{name} must be a non-empty string without whitespace, got {value!r}")


def _check_port(name: str, value: int) -> None:
    # bool is a subclass of int in Python: refuse True/False explicitly.
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise ValueError(f"{name} must be an integer between 1 and 65535, got {value!r}")


def ssh_config_block(
    alias: str,
    hostname: str,
    user: str,
    identity_file: str = "~/.ssh/id_ed25519",
    port: int = 22,
    local_forwards: list[tuple[int, str, int]] | None = None,
) -> str:
    """Return the ``Host`` block of an SSH client configuration (P01.14).

    See the stub (katas/ssh_config.py) for the full contract.
    """
    _check_word("alias", alias)
    if "*" in alias or "?" in alias:
        raise ValueError(f"alias must not contain the wildcards * or ?, got {alias!r}")
    _check_word("hostname", hostname)
    _check_word("user", user)
    _check_word("identity_file", identity_file)
    _check_port("port", port)

    lines = [
        f"Host {alias}",
        f"    HostName {hostname}",
        f"    User {user}",
        f"    Port {port}",
        f"    IdentityFile {identity_file}",
    ]
    for local_port, remote_host, remote_port in local_forwards or []:
        _check_port("local port", local_port)
        _check_word("remote host", remote_host)
        _check_port("remote port", remote_port)
        lines.append(f"    LocalForward {local_port} {remote_host}:{remote_port}")
    return "\n".join(lines) + "\n"
