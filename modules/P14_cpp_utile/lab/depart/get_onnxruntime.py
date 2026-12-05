"""Install the C/C++ library of ONNX Runtime 1.32.0 for the lab (P14, step A).

    python get_onnxruntime.py                     # into ~/opt/onnxruntime-1.32.0
    python get_onnxruntime.py --dest /opt/ort     # elsewhere

Where it comes from: the official NuGet package Microsoft.ML.OnnxRuntime 1.32.0 (nuget.org,
published by Microsoft on 13 November 2026), checked by its SHA-256. The usual archive
onnxruntime-linux-x64-1.32.0.tgz of the GitHub releases cannot be downloaded since the
repository github.com/microsoft/onnxruntime answers 404 (17 November 2026, P14 §7). The
package holds every platform (184 MB): only the Linux x86-64 library, the headers and the
licence are kept, in the layout of the GitHub archive:

    onnxruntime-1.32.0/include/onnxruntime_cxx_api.h ...   (the headers)
    onnxruntime-1.32.0/lib/libonnxruntime.so.1.32.0        (the library)
    onnxruntime-1.32.0/lib/libonnxruntime.so.1 -> ...      (symbolic links, as in the archive)
    onnxruntime-1.32.0/lib/libonnxruntime.so -> ...
"""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.32.0"
URL = (
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/"
    f"{VERSION}/microsoft.ml.onnxruntime.{VERSION}.nupkg"
)
SHA256 = "a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db"
SIZE = 184_391_411
LIBRARY = "runtimes/linux-x64/native/libonnxruntime.so"
HEADERS = "build/native/include/"
LICENCES = ("LICENSE", "ThirdPartyNotices.txt")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: Path) -> None:
    print(f"downloading {URL} ({SIZE / 1e6:.0f} MB)")
    with urllib.request.urlopen(URL) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    found = sha256_of(path)
    if found != SHA256:
        raise SystemExit(f"SHA-256 mismatch: expected {SHA256}, got {found}; nothing installed")
    print("package: SHA-256 OK")


def install(package: Path, dest: Path) -> None:
    include, lib = dest / "include", dest / "lib"
    include.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        headers = [n for n in archive.namelist() if n.startswith(HEADERS) and n.endswith(".h")]
        for name in headers:
            (include / Path(name).name).write_bytes(archive.read(name))
        real = lib / f"libonnxruntime.so.{VERSION}"
        real.write_bytes(archive.read(LIBRARY))
        real.chmod(0o755)
        for name in LICENCES:
            (dest / name).write_bytes(archive.read(name))
    for link, target in (("libonnxruntime.so.1", real.name), ("libonnxruntime.so", real.name)):
        path = lib / link
        if path.is_symlink() or path.exists():
            path.unlink()
        os.symlink(target, path)
    print(f"{dest}: {len(headers)} headers in include/, {real.stat().st_size / 1e6:.1f} MB in lib/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=Path.home() / "opt" / f"onnxruntime-{VERSION}")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:  # the 184 MB package is deleted at the end
        package = Path(tmp) / "onnxruntime.nupkg"
        download(package)
        install(package, args.dest.expanduser())


if __name__ == "__main__":
    main()
