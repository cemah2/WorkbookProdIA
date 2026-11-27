import json

import pytest

from textstats.cli import main


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "texte.txt"
    path.write_text("le chat et le chien et le rat", encoding="utf-8")
    return path


def test_text_output(sample, capsys):
    assert main([str(sample), "--top", "2"]) == 0
    assert capsys.readouterr().out == "le\t3\net\t2\n"


def test_json_output(sample, capsys):
    assert main([str(sample), "--top", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [{"word": "le", "count": 3}]


def test_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "absent.txt")]) == 1
    assert "file not found" in capsys.readouterr().err
