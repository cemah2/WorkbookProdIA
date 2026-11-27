"""Tests of P01.13 (modules/P01_homelab/katas/disk_usage.py)."""

import platform
import shutil
import subprocess

import pytest

# A real `df -P -B1` output (generation machine), plus two added lines: a mount point
# containing spaces, and a pseudo-filesystem whose capacity is '-'.
DF_OUTPUT = """Filesystem                      1-blocks        Used    Available Capacity Mounted on
tmpfs                         8413396992       20480   8413376512       1% /dev/shm
/dev/vda                    270553174016 13936570368  31210196992      31% /
/dev/vdc                       438116352   400224256     29110272      94% /opt/claude-code
/dev/sdb1                  1000000000000 912000000000 88000000000      92% /mnt/disque usb
none                                   0           0            0        - /sys/fs/bpf
"""


def test_parse_df_number_of_entries_and_order(kata):
    m = kata("disk_usage")
    entries = m.parse_df(DF_OUTPUT)
    mounts = [e["mountpoint"] for e in entries] if isinstance(entries, list) else entries
    expected = ["/dev/shm", "/", "/opt/claude-code", "/mnt/disque usb", "/sys/fs/bpf"]
    assert mounts == expected, f"points de montage : attendu {expected}, obtenu {mounts!r}"


def test_parse_df_values_of_one_line(kata):
    m = kata("disk_usage")
    root = m.parse_df(DF_OUTPUT)[1]
    expected = {
        "filesystem": "/dev/vda",
        "size": 270553174016,
        "used": 13936570368,
        "available": 31210196992,
        "use_percent": 31,
        "mountpoint": "/",
    }
    assert root == expected, f"ligne de /dev/vda : attendu {expected}, obtenu {root!r}"


def test_parse_df_mountpoint_with_spaces_and_dash_capacity(kata):
    m = kata("disk_usage")
    entries = m.parse_df(DF_OUTPUT)
    usb, bpf = entries[3], entries[4]
    assert usb["mountpoint"] == "/mnt/disque usb", (
        f"attendu le point de montage '/mnt/disque usb', obtenu {usb['mountpoint']!r} "
        "(le point de montage est la dernière colonne et peut contenir des espaces)"
    )
    assert bpf["use_percent"] is None, (
        f"capacité « - » : attendu None, obtenu {bpf['use_percent']!r}"
    )


def test_parse_df_rejects_other_text(kata, expect_error):
    m = kata("disk_usage")
    text = "total 12\ndrwxr-xr-x 2 root root 4096 .\n"
    expect_error(ValueError, lambda: m.parse_df(text), "un texte qui n'est pas une sortie de df")


def test_full_filesystems(kata):
    m = kata("disk_usage")
    entries = m.parse_df(DF_OUTPUT)
    result = m.full_filesystems(entries, threshold=90)
    assert result == ["/opt/claude-code", "/mnt/disque usb"], (
        f"seuil 90 % : attendu ['/opt/claude-code', '/mnt/disque usb'], obtenu {result!r}"
    )
    result = m.full_filesystems(entries, threshold=94)
    assert result == ["/opt/claude-code"], (
        f"seuil 94 % (inclus) : attendu ['/opt/claude-code'], obtenu {result!r}"
    )


@pytest.mark.parametrize("threshold", [-1, 101])
def test_full_filesystems_rejects_bad_threshold(kata, expect_error, threshold):
    m = kata("disk_usage")
    expect_error(
        ValueError, lambda: m.full_filesystems([], threshold=threshold), f"seuil {threshold}"
    )


def test_parse_df_on_this_machine_matches_python(kata):
    """The oracle: shutil.disk_usage asks the kernel directly (the same statvfs call as df)."""
    if platform.system() != "Linux" or shutil.which("df") is None:
        pytest.skip("test réservé à Linux (df -B1 est une option de GNU df)")
    m = kata("disk_usage")
    out = subprocess.run(["df", "-P", "-B1", "/"], capture_output=True, text=True, check=True)
    entry = m.parse_df(out.stdout)[0]
    usage = shutil.disk_usage("/")
    tolerance = 256 * 1024**2  # the disk may change slightly between the two calls
    assert abs(entry["size"] - usage.total) <= tolerance, (
        f"taille de / : attendu {usage.total} octets (shutil), obtenu {entry['size']}"
    )
    assert abs(entry["available"] - usage.free) <= tolerance, (
        f"disponible sur / : attendu {usage.free} octets (shutil), obtenu {entry['available']}"
    )
