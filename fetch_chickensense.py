"""Download only the labeled part of the public ChickenSense dataset.

ChickenSense (https://zenodo.org/records/8212853, CC BY 4.0) ships as one 69 GB
zip. The 36 labeled 30-second recordings and labels.json sit in its first
~48 MB, so this script fetches that byte range and unpacks those entries.
"""
import argparse
import hashlib
import struct
import urllib.request
import zlib
from pathlib import Path

URL = "https://zenodo.org/records/8212853/files/Dataset.zip?download=1"
PREFIX = "Dataset/labeled/"
# Offset of the first entry after Dataset/labeled/ ("Dataset/raw/") in Dataset.zip v1.
LABELED_END = 48354036
SHA256 = "labeled_prefix.sha256"


def read_entries(data):
    """Yield (name, bytes) for every complete local file entry in a zip prefix."""
    position = 0
    while position + 30 <= len(data) and data[position:position + 4] == b"PK\x03\x04":
        (_, flags, method, _, _, crc, size, raw_size, name_len, extra_len) = struct.unpack(
            "<HHHHHIIIHH", data[position + 4:position + 30])
        if flags & 0x08:
            raise SystemExit("Entries with trailing data descriptors are not supported")
        name = data[position + 30:position + 30 + name_len].decode()
        start = position + 30 + name_len + extra_len
        payload = data[start:start + size]
        if len(payload) < size:
            return
        if method == 8:
            payload = zlib.decompress(payload, -15)
        elif method != 0:
            raise SystemExit(f"Unsupported compression in {name}")
        if len(payload) != raw_size or zlib.crc32(payload) != crc:
            raise SystemExit(f"Checksum mismatch in {name}")
        yield name, payload
        position = start + size


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="Folder to unpack Dataset/labeled/ into")
    parser.add_argument("--prefix-file", type=Path, help="Use an already downloaded zip prefix")
    args = parser.parse_args()
    if args.prefix_file:
        data = args.prefix_file.read_bytes()
    else:
        request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{LABELED_END - 1}"})
        with urllib.request.urlopen(request) as response:
            if response.status != 206:
                raise SystemExit(f"Server ignored the byte range (HTTP {response.status})")
            data = response.read()
    count = 0
    for name, payload in read_entries(data):
        if not name.startswith(PREFIX) or name.endswith("/"):
            continue
        target = args.out / name[len(PREFIX):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        count += 1
    (args.out / SHA256).write_text(hashlib.sha256(data).hexdigest() + "\n")
    print(f"Unpacked {count} files into {args.out}")


if __name__ == "__main__":
    main()
