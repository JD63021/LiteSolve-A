import numpy as np


def exterior(e):
    local = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    keys = np.sort(e[:, local].reshape(-1, 3), axis=1)
    order = np.lexsort(keys.T[::-1])
    keys = keys[order]
    same = np.all(keys[1:] == keys[:-1], axis=1)
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Nonmanifold face")
    single = ~(np.r_[False, same] | np.r_[same, False])
    idx = order[single]
    return keys[single], idx // 4, idx % 4


def classify(mesh, faces, x, c):
    from nodals_gui.unified_surface import group_arrays

    def keys(f):
        f = np.ascontiguousarray(np.sort(f, axis=1), dtype=np.int32)
        return f.view([("a", "i4"), ("b", "i4"), ("c", "i4")]).ravel()

    patches = {}
    tags = np.full(len(faces), -1, "i")
    lookup = keys(faces)
    for name, f in group_arrays(mesh, c).items():
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.min() < 0
            or f.max() >= len(x)
        ):
            raise ValueError("Invalid patch " + name)
        k = keys(f)
        ii = np.searchsorted(lookup, k)
        if (
            np.any(ii >= len(tags))
            or np.any(lookup[ii] != k)
            or np.any(tags[ii] >= 0)
            or len(np.unique(ii)) != len(ii)
        ):
            raise ValueError("Invalid or duplicate face in " + name)
        tags[ii] = {
            "wall_function": 0,
            "velocity_inlet": 1,
            "pressure_outlet": 2,
            "slip": 4,
        }[c["boundaries"][name]["type"]]
        patches[name] = ii
    if np.any(tags < 0) or not {0, 1, 2} <= set(tags):
        raise ValueError(
            "Need complete named patches with inlet, outlet and physical wall"
        )
    return tags, patches
