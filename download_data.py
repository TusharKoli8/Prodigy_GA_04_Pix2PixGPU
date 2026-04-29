import urllib.request, zipfile, os

URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz"
os.makedirs("data", exist_ok=True)

print("Downloading facades dataset...")
urllib.request.urlretrieve(URL, "data/facades.tar.gz")

import tarfile
with tarfile.open("data/facades.tar.gz") as f:
    f.extractall("data/")
print("Done!")