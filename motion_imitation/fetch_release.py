"""Fetch and verify the three artifacts used by the upstream v1.1 G2 simulation."""
import hashlib
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
URL = ("https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/"
       "releases/download/v1.1/e24_0355000_lean35kfs.tar.gz")
ARCHIVE_SHA256 = "16a85ae9df669e2516c721050d2fa5fe2fa67627ac5b2edc76a3271732afaf9d"
FILES = {
    "deploy_artifacts/e24_0355000/policy.onnx":
        "479faa5d196a53be6575b9abb59740349decfa3643f386f4ad845650e74b04ed",
    "deploy_artifacts/e24_0355000/deploy_config.json":
        "081c789e95c40e30554b0164a3253c0672c568462fc0041d8407c7f54c6ffe38",
    "deploy_artifacts/clips/shanshen_duosuomao_lean35kfs_pad2.npz":
        "bdf3f73396fa53b85632d882313f843d5a4cdea73765dcd0ae246a50e96455d1",
}


def copy_verified(source, destination, checksum):
    digest = hashlib.sha256()
    with destination.open("wb") as writer:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            writer.write(chunk)
    if digest.hexdigest() != checksum:
        raise ValueError(f"SHA256 mismatch for {destination.name}")


def main():
    root = HERE / "upstream"
    if all((root / k).is_file() and hashlib.sha256((root/k).read_bytes()).hexdigest() == v
           for k, v in FILES.items()):
        print("All three v1.1 artifacts are present and verified.")
        return
    with TemporaryDirectory(dir=HERE) as temp:
        tmp = Path(temp)
        archive = tmp / "release.tar.gz"
        with urlopen(Request(URL, headers={"User-Agent":"G1-MuJoCo-reproduction"}), timeout=90) as response:
            copy_verified(response, archive, ARCHIVE_SHA256)
        seen = set()
        with tarfile.open(archive,"r|gz") as tar:
            for item in tar:
                if item.name in FILES and item.isfile():
                    with tar.extractfile(item) as reader:
                        copy_verified(reader, tmp/Path(item.name).name, FILES[item.name])
                    seen.add(item.name)
                    if seen == set(FILES):
                        break
        if seen != set(FILES):
            raise ValueError("Release package is missing a required asset")
        for name in FILES:
            dest=root/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            (tmp/Path(name).name).replace(dest)
    print("Verified v1.1 release and installed the three simulation artifacts.")


if __name__=="__main__":
    main()
