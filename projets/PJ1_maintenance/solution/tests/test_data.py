import io
import zipfile

import pytest

from maintenance import data


def test_load_raw_reads_a_file_with_a_bom(tmp_path):
    header = ",".join(data.COLUMNS)
    row = "1,M14860,M,298.1,308.6,1551,42.8,0,0,0,0,0,0,0"
    path = tmp_path / "ai4i2020.csv"
    path.write_bytes(b"\xef\xbb\xbf" + f"{header}\n{row}\n".encode())
    df = data.load_raw(path)
    assert list(df.columns) == list(data.COLUMNS.values())
    assert df.loc[0, "udi"] == 1


def test_load_raw_reports_missing_columns(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("UDI,Type\n1,M\n")
    with pytest.raises(ValueError, match="Torque"):
        data.load_raw(path)


def test_download_refuses_an_unexpected_file(tmp_path):
    archive = tmp_path / "fake.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(data.CSV_NAME, "UDI,Type\n1,M\n")
    archive.write_bytes(buffer.getvalue())
    dest = tmp_path / "data"
    with pytest.raises(ValueError, match="unexpected"):
        data.download(dest, url=archive.as_uri())
    assert not (dest / data.CSV_NAME).exists()  # nothing half-verified is left behind


def test_split_keeps_the_failure_rate(readings):
    train, test = data.split(readings, test_size=0.25, seed=0)
    assert len(test) == 150
    assert test["failure"].mean() == pytest.approx(readings["failure"].mean(), abs=0.01)


def test_remove_model_dir_only_deletes_a_model_folder(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("")
    with pytest.raises(ValueError, match="not a model folder"):
        data.remove_model_dir(project)  # a typo such as `--local .`
    assert (project / "pyproject.toml").exists()
    model = tmp_path / "model"
    model.mkdir()
    (model / "MLmodel").write_text("")
    data.remove_model_dir(model)
    assert not model.exists()
