import xml.etree.ElementTree as ET
from pathlib import Path


def test_packaged_urdf_is_self_contained_without_vendor_assets():
    package_dir = Path(__file__).parents[3] / "src" / "lerobot" / "robots" / "revo2_urdf"
    urdf_path = package_dir / "assets" / "revo2_right" / "urdf" / "revo2_right_hand.urdf"

    assert urdf_path.is_file()
    assert (package_dir / "assets" / "revo2_right" / "LICENSE").is_file()
    assert (package_dir / "assets" / "revo2_right" / "SOURCE.md").is_file()

    mesh_paths = [
        mesh.attrib["filename"] for mesh in ET.parse(urdf_path).iterfind(".//mesh")
    ]
    assert mesh_paths
    assert all(not mesh_path.startswith("package://") for mesh_path in mesh_paths)
    assert all((urdf_path.parent / mesh_path).is_file() for mesh_path in mesh_paths)
