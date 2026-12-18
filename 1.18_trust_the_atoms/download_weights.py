"""Download this challenge's trained weights from Google Drive and unpack them where the scripts expect them.

    python download_weights.py            # run from this folder

Fetches 1.18.zip into work/ (or uses 1.18.zip if you already downloaded it into this folder or work/), checks every file against the SHA-256 list in the zip's README.md, and extracts it here,
which creates work/runs/... (the paths the scripts read). Standard library only.
"""
import hashlib, html, os, re, sys, urllib.parse, urllib.request, zipfile

NUM = "1.18"
URL = "https://drive.google.com/file/d/1XZfpdUWk3h_zsHrj4CulPgAQSsXWxJ2o/view?usp=drive_link"
FILE_ID = re.search(r"/d/([\w-]+)", URL).group(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def fetch(file_id, dest):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    for _ in range(3):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}))
        if "text/html" not in r.headers.get("Content-Type", ""):
            total, done = int(r.headers.get("Content-Length", 0)), 0
            with open(dest + ".part", "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk); done += len(chunk)
                    if total: print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
            print(); os.replace(dest + ".part", dest)
            return
        page = r.read().decode("utf-8", "replace")          # large files: confirmation form
        form = re.search(r'<form[^>]*action="([^"]+)"(.*?)</form>', page, re.S)
        if not form: sys.exit("Google Drive did not return the file. Download it by hand from " + URL)
        fields = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', form.group(2)))
        url = html.unescape(form.group(1)) + "?" + urllib.parse.urlencode(fields)
    sys.exit("Could not download " + URL)


def main():
    local = next((p for p in (os.path.join(HERE, f"1.18.zip"), os.path.join(HERE, "work", f"1.18.zip")) if os.path.exists(p)), None)
    if local:
        print(f"Using {local}")
    else:
        local = os.path.join(HERE, "work", f"1.18.zip"); os.makedirs(os.path.dirname(local), exist_ok=True)
        print(f"Downloading 1.18.zip from Google Drive ..."); fetch(FILE_ID, local)
    z = zipfile.ZipFile(local)
    sums = dict((p, h) for h, p in re.findall(r"^([0-9a-f]{64})  (\S+)$", z.read("README.md").decode(), re.M))
    for name in z.namelist():
        if name == "README.md": continue
        if not name.startswith("work/") or ".." in name.split("/"): sys.exit(f"Unexpected path in zip: {name}")
        blob = z.read(name)   # one checkpoint at a time
        if sums.get(name) != hashlib.sha256(blob).hexdigest(): sys.exit(f"Checksum mismatch: {name}")
        dest = os.path.join(HERE, name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest, "wb").write(blob)
        print(f"  {name}  ({len(blob) / 1e6:.1f} MB) ok")
    open(os.path.join(HERE, "work", f"WEIGHTS_1.18.md"), "wb").write(z.read("README.md"))
    print(f"Done. File descriptions: work/WEIGHTS_1.18.md (the zip is kept at {os.path.relpath(local, HERE)}; delete it if you like)")


if __name__ == "__main__":
    main()
