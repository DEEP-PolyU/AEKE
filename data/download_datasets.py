"""Optional local downloader. Verify the pinned upstream files before use."""
import argparse
import hashlib
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
from urllib.request import Request, urlopen

FB_ZIP = "FB15K-237.2.zip"
FB_URL = "https://download.microsoft.com/download/8/7/0/8700516a-ab3d-4850-b4bb-805c515aece1/" + FB_ZIP
MMKB_URL = "https://raw.githubusercontent.com/mniepert/mmkb/dc1c89cac110ddbb9944d6ed5ab2b3c2339d320c/"
SHA256 = {
    FB_ZIP: "40bd8dca0e5a93f8c25b077b8f173f9a6660818f235bb5a6bb67c87d45f2da40",
    "DB15K_EntityTriples.txt": "88e96600a24fc2606c2bf5fe81ce7b6e3753542f489fefe8ac5f2a024b65e222",
    "DB15K_NumericalTriples.txt": "ed071e94e4f825582089887cbe66895994f00858e23a0fe9cc38831016a7130a",
    "YAGO15K_EntityTriples.txt": "a3cd0d87ceedd3f00cd8941b3c338e896c7529a78c7ce22afff0eaefb3c53211",
    "YAGO15K_NumericalTriples.txt": "5fbe5c6ab0ac9dd2ec1c393ac35abc7a7043ba851747b6f3033940751610a1e8",
    "FB15K_NumericalTriples.txt": "9fd4f2dfe95af2bc4caa6ce1db84641168f42be759217dfbfcf95ca79d5aa0f3",
}
DATASETS = ("FB15K-237", "DB15K", "YAGO15K")
ATTRIBUTE_MODES = ("auto", "required", "none")


def verify(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(f"{name}: SHA-256 mismatch. Check the source and retry with a fresh file.")


def download(name, directory):
    path = directory / name
    if path.exists():
        verify(path, name)
        print(f"Verified existing file {path}")
        return
    url = FB_URL if name == FB_ZIP else MMKB_URL + name.split("_")[0] + "/" + name
    print(f"Fetching {url}")
    request = Request(url, headers={"User-Agent": "AEKE-academic-downloader/2.0"})
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / name
        with urlopen(request, timeout=90, context=context) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        verify(partial, name)
        partial.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--raw", type=Path, default=Path("data/raw_sources"))
    parser.add_argument("--attribute-mode", choices=ATTRIBUTE_MODES, default="auto",
                        help="auto and required fetch benchmark attributes. none fetches triples only.")
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    name = args.dataset
    if name == "FB15K-237":
        download(FB_ZIP, args.raw)
        name = "FB15K"
    else:
        download(name + "_EntityTriples.txt", args.raw)
    if args.attribute_mode != "none":
        download(name + "_NumericalTriples.txt", args.raw)
