"""Download the benchmark data (3.6 GB) and check it: python fetch_data.py [folder, default data/]
Files that are already there and correct are skipped. The unit tests need none of this."""
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HUB = "https://huggingface.co"
GPT2, QWEN = f"{HUB}/openai-community/gpt2/resolve/main", f"{HUB}/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323"
ROWS = "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split={}&offset={}&length=100"
FILES = {  # name: (source, SHA-256)
    "vocab.json": (f"{GPT2}/vocab.json", "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"),
    "merges.txt": (f"{GPT2}/merges.txt", "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
    "wikitext2_test.json": (("test", 4358), "4d4ef5d2c3168130dfb8ac918b1365f19f897ba66bd2e3c00158e1e887510156"),
    "wikitext2_validation.json": (("validation", 3760), "cbe287d3fd35b89e1becd9c0ca4d05bda8f22b89d2186dc27bd2987b3632ab84"),
    "qwen/LICENSE": (f"{QWEN}/LICENSE", "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "qwen/config.json": (f"{QWEN}/config.json", "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77"),
    "gpt2.safetensors": (f"{GPT2}/model.safetensors", "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
    "qwen/model.safetensors": (f"{QWEN}/model.safetensors", "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796")}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(split, offset):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(ROWS.format(split, offset), timeout=30) as r:
                return [row["row"]["text"] for row in json.load(r)["rows"]]
        except OSError:
            time.sleep(3 * (attempt + 1))
    sys.exit(f"the dataset server does not answer ({split}, row {offset}); try again later")


def fetch(source, path):
    if isinstance(source, str):
        urllib.request.urlretrieve(source, path)
    else:
        with ThreadPoolExecutor(4) as pool:
            path.write_text(json.dumps([t for page in pool.map(lambda i: rows(source[0], i), range(0, source[1], 100)) for t in page]), "utf-8")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).parent / "data"
    for name, (source, want) in FILES.items():
        path = folder / name
        if path.exists() and sha256(path) == want:
            print(f"{name}: already there")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        print(f"{name}: downloading", flush=True)
        fetch(source, part)
        if sha256(part) != want:
            sys.exit(f"{name}: wrong checksum, kept as {part}")
        part.replace(path)
        print(f"{name}: downloaded and checked")
