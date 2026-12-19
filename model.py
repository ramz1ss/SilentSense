"""Install the optional research model separately from the Apache-2.0 application."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "models"
BASE = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
FILES = {
    "tokens.json": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
    "lipread_ctc.int8.onnx": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
}


def valid(path, expected):
    if not path.is_file():
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def check(download=False):
    for name, expected in FILES.items():
        path = ROOT / name
        if valid(path, expected):
            continue
        if not download:
            raise ValueError(f"Missing or damaged {name}. Run python model.py first.")
        ROOT.mkdir(exist_ok=True)
        temp = path.with_suffix(".part")
        print("Downloading", name, flush=True)
        try:
            with urlopen(f"{BASE}/resolve/main/{name}", timeout=120) as src, temp.open("wb") as dst:
                copyfileobj(src, dst)
            if not valid(temp, expected):
                raise ValueError("Unexpected file checksum. Review upstream changes before retrying.")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    print("English Auto-AVSR model for non-commercial research only.", BASE)
    if input("Download and verify about 203 MB under these terms? [y/N] ").lower() == "y":
        check(True)
        print("Model ready.")
