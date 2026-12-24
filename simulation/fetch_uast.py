"""Fetch the optional UAST baseline checkpoint from its pinned upstream revision."""
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

REVISION = "1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf"
NAME = "UAST/saved/UAST_track/epoch50.pth"
URL = f"https://raw.githubusercontent.com/qinliangql/UAST/{REVISION}/{NAME}"
SHA256 = "bb8a6a431bebdaea2781ee1b70ca9cfb40537caa654ca3c87ccf202e51d1703b"
TARGET = Path(__file__).resolve().parent / "third_party" / "UAST" / NAME


def verify(path):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected checkpoint digest at {path}")


def main():
    if TARGET.is_file():
        verify(TARGET)
    else:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=TARGET.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with urlopen(URL, timeout=90) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify(tmp)
            tmp.replace(TARGET)
        finally:
            tmp.unlink(missing_ok=True)
    print("Verified UAST checkpoint:", TARGET)


if __name__ == "__main__":
    main()
