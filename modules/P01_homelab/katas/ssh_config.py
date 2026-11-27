"""P01 · Writing a block of ~/.ssh/config, the file that gives a short name to a server.

Complete the function in YOUR copy (mon_travail/P01_homelab/katas/ssh_config.py), then run:

    python -m pytest modules/P01_homelab -q -k ssh
"""

from __future__ import annotations


def ssh_config_block(
    alias: str,
    hostname: str,
    user: str,
    identity_file: str = "~/.ssh/id_ed25519",
    port: int = 22,
    local_forwards: list[tuple[int, str, int]] | None = None,
) -> str:
    """Return the ``Host`` block of an SSH client configuration (P01.14).

    The block has exactly these lines, in this order, each option indented by four spaces,
    and ends with a newline::

        Host <alias>
            HostName <hostname>
            User <user>
            Port <port>
            IdentityFile <identity_file>
            LocalForward <local_port> <remote_host>:<remote_port>   (one line per forward)

    Parameters
    ----------
    alias : str
        The short name typed after ``ssh`` (``ssh dev``). Non-empty, without whitespace,
        and without the wildcard characters ``*`` and ``?``.
    hostname : str
        The real address of the server (IP address or DNS name). Non-empty, without whitespace.
    user : str
        The user name on the server. Non-empty, without whitespace.
    identity_file : str, default "~/.ssh/id_ed25519"
        Path of the PRIVATE key to use. Non-empty, without whitespace.
    port : int, default 22
        TCP port of the SSH server, between 1 and 65535.
    local_forwards : list of (int, str, int), optional
        Tunnels to open: ``(local_port, remote_host, remote_port)``; both ports between
        1 and 65535. ``None`` or an empty list: no ``LocalForward`` line.

    Returns
    -------
    str
        The block, ending with ``"\\n"``.

    Raises
    ------
    ValueError
        If an argument breaks one of the rules above.

    Examples
    --------
    >>> print(ssh_config_block("dev", "192.168.1.50", "alice"), end="")
    Host dev
        HostName 192.168.1.50
        User alice
        Port 22
        IdentityFile ~/.ssh/id_ed25519
    """
    raise NotImplementedError("P01.14")
