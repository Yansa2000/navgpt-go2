"""Scene asset conventions shared by data checks and the simulator."""

from pathlib import Path


GS_SUFFIXES = (".gs.ply", ".3dgs.ply")
BACKENDS = ("habitat", "habitat_gs")


def is_gaussian_scene(scene):
    return str(scene).endswith(GS_SUFFIXES)


def navmesh_path(scene):
    """GS assets use scene.gs.ply + scene.navmesh; meshes use scene.glb, etc."""
    value = str(scene)
    for suffix in GS_SUFFIXES + (".mesh.ply",):
        if value.endswith(suffix):
            return Path(value[:-len(suffix)] + ".navmesh")
    return Path(value).with_suffix(".navmesh")


def validate_scene_options(backend, scene_dataset_config=None):
    if backend not in BACKENDS:
        raise ValueError("environment.backend must be one of {}".format(", ".join(BACKENDS)))
    if scene_dataset_config and not Path(scene_dataset_config).is_file():
        raise ValueError("scene dataset config not found: " + str(scene_dataset_config))


def validate_scene_backend(scene, backend):
    if is_gaussian_scene(scene) and backend != "habitat_gs":
        raise ValueError("GS scene {} requires environment.backend: habitat_gs "
                         "and an Environment Python with Habitat-GS installed".format(scene))


def load_gaussian_transform(path):
    """Read an explicit G -> mesh-navigation-frame similarity transform."""
    import json
    import numpy as np

    document = json.loads(Path(path).read_text())
    if document.get("source") != "G" or document.get("target") != "H":
        raise ValueError("Gaussian transform must map source G to target H")
    matrix = np.asarray(document["matrix"], dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Gaussian transform must be a finite affine 4x4 matrix")
    scale = float(np.cbrt(np.linalg.det(matrix[:3, :3])))
    if scale <= 0 or not np.allclose((matrix[:3, :3] / scale).T @ (matrix[:3, :3] / scale), np.eye(3), atol=1e-6):
        raise ValueError("Gaussian transform must have a positive uniform scale and a proper rotation")
    return matrix
