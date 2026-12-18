"""Audit vendor description ZIPs in place without extracting or running them."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def inspect(path):
    with path.open("rb") as stream:
        sha256 = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
    with ZipFile(path) as archive:
        files = set(archive.namelist())
        urdfs = sorted(p for p in files if p.endswith(".urdf"))
        if len(urdfs) != 1:
            raise ValueError(f"{path}: expected exactly one URDF")
        prefix = urdfs[0].split("/")[0]
        robot = ET.fromstring(archive.read(urdfs[0]))
        joints = {joint.attrib["name"]: joint for joint in robot.findall("joint")}
        links = {link.attrib["name"] for link in robot.findall("link")}
        referenced = {mesh.attrib["filename"] for mesh in robot.findall(".//mesh")}
        missing = sorted(uri for uri in referenced if not uri.startswith(f"package://{prefix}/")
                         or uri.removeprefix("package://") not in files)
        arms = {}
        for side in ("left", "right"):
            arm = [joints.get(f"{side}_tl_robot_joint{i}") for i in range(1, 8)]
            present = [joint for joint in arm if joint is not None]
            arms[side] = {
                "joints": [joint.attrib["name"] for joint in present],
                "types": [joint.attrib["type"] for joint in present],
                "limits_raw": [joint.find("limit").attrib if joint.find("limit") is not None
                               else None for joint in present],
                "link7_present": f"{side}_tl_robot_link7" in links,
                "stock_gripper_children_of_link7": sorted(
                    j.find("child").attrib["link"] for j in joints.values()
                    if j.find("parent").attrib["link"] == f"{side}_tl_robot_link7"),
            }
        return {
            "archive": str(path.resolve()),
            "local_sha256_identifier_not_authentication": sha256.hexdigest(),
            "urdf": urdfs[0],
            "links": len(links),
            "joints": len(joints),
            "mesh_references": len(referenced),
            "missing_or_unresolved_mesh": missing,
            "has_srdf": any(name.endswith(".srdf") for name in files),
            "arms": arms,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([inspect(path) for path in args.archives], ensure_ascii=False, indent=2))
