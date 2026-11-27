"""Tests of P01.15 (modules/P01_homelab/katas/backup.sh): a bash script with bugs to fix."""

import shutil
import subprocess
import tarfile

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("tar") is None, reason="bash et tar nécessaires"
)


def make_source(parent, name):
    """A folder with two files and a subfolder."""
    src = parent / name
    (src / "sub").mkdir(parents=True)
    (src / "notes.txt").write_text("hello\n")
    (src / "sub" / "data.csv").write_text("a,b\n1,2\n")
    return src


def run_backup(script, *args, cwd):
    return subprocess.run(
        ["bash", str(script), *map(str, args)], capture_output=True, text=True, cwd=cwd, check=False
    )


def archive_members(path):
    with tarfile.open(path, "r:gz") as tar:
        return sorted(m.name for m in tar.getmembers() if m.isfile())


def test_creates_missing_destination(kata_file, tmp_path):
    script = kata_file("backup.sh")
    src = make_source(tmp_path, "projet")
    dest = tmp_path / "sauvegardes" / "2026"  # does not exist yet
    proc = run_backup(script, src, dest, cwd=tmp_path)
    archive = dest / "projet.tar.gz"
    obtained = "une archive" if archive.exists() else "aucune archive"
    assert proc.returncode == 0 and archive.exists(), (
        f"dossier de destination absent : attendu le code 0 et {archive.name} créé dans "
        f"sauvegardes/2026/, obtenu le code {proc.returncode} et {obtained} ; "
        f"stderr : {proc.stderr.strip()!r}"
    )


def test_paths_with_spaces(kata_file, tmp_path):
    script = kata_file("backup.sh")
    src = make_source(tmp_path / "mes documents", "projet IA")
    dest = tmp_path / "disque externe"
    dest.mkdir()
    proc = run_backup(script, src, dest, cwd=tmp_path)
    archive = dest / "projet IA.tar.gz"
    obtained = "une archive" if archive.exists() else "aucune archive"
    assert proc.returncode == 0 and archive.exists(), (
        f"chemins avec espaces : attendu le code 0 et « {archive.name} » créé, obtenu le code "
        f"{proc.returncode} et {obtained} ; stderr : {proc.stderr.strip()!r}"
    )
    members = archive_members(archive)
    expected = ["projet IA/notes.txt", "projet IA/sub/data.csv"]
    assert members == expected, f"contenu de l'archive : attendu {expected}, obtenu {members}"


def test_missing_source_fails_cleanly(kata_file, tmp_path):
    script = kata_file("backup.sh")
    dest = tmp_path / "out"
    dest.mkdir()
    proc = run_backup(script, tmp_path / "nexiste_pas", dest, cwd=tmp_path)
    assert proc.returncode == 1, (
        f"dossier source absent : attendu le code de sortie 1, obtenu {proc.returncode} "
        "(un script qui échoue ne doit pas finir avec le code 0)"
    )
    assert proc.stderr.strip(), "dossier source absent : attendu un message d'erreur sur stderr"
    assert list(dest.iterdir()) == [], (
        f"dossier source absent : attendu aucune archive, trouvé {[p.name for p in dest.iterdir()]}"
    )
