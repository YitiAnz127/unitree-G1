"""Fetch only the G1 29-DoF model and Unitree's pinned velocity policy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MODEL_REV = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"
POLICY_REV = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
RAW = "https://raw.githubusercontent.com/unitreerobotics"
MODEL = f"{RAW}/unitree_mujoco/{MODEL_REV}"
POLICY = f"{RAW}/unitree_rl_lab/{POLICY_REV}"


def download(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        return
    error = None
    for _ in range(3):
        try:
            with urlopen(source, timeout=60) as stream:
                data = stream.read()
            if not data or data.startswith(b"version https://git-lfs"):
                raise OSError(f"Empty source or unresolved LFS pointer: {source}")
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(data)
            part.replace(target)
            return
        except OSError as exc:
            error = exc
    raise RuntimeError(f"Failed to fetch {source}") from error


if __name__ == "__main__":
    model_dir = f"{MODEL}/unitree_robots/g1"
    policy_dir = f"{POLICY}/deploy/robots/g1_29dof/config/policy/velocity/v0"
    xml = ASSETS / "g1_29dof.xml"
    download(f"{model_dir}/g1_29dof.xml", xml)
    files = [(f"{model_dir}/meshes/{mesh.get('file')}", ASSETS / "meshes" / mesh.get("file"))
             for mesh in ET.parse(xml).findall(".//asset/mesh")]
    files += [(f"{policy_dir}/exported/policy.onnx", ASSETS / "policy.onnx"),
              (f"{policy_dir}/params/deploy.yaml", ASSETS / "deploy.yaml"),
              (f"{MODEL}/LICENSE", ASSETS / "LICENSE-model"),
              (f"{POLICY}/LICENCE", ASSETS / "LICENSE-policy")]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda item: download(*item), files))
    print(f"Fetched {len(files) + 1} files under {ASSETS}")
