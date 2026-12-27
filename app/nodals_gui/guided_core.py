"""Geometry-first preparation and run controls for the guided CPU workflow."""
import json
from pathlib import Path
import numpy as np
from . import preprocess


def mesh_sizes(meta, h, local):
    h = preprocess.positive(h, 'Global mesh size')
    tags = {str(s['tag']) for s in meta['surfaces']}
    if set(local) != tags:
        raise ValueError('Local mesh sizes must match the scanned faces.')
    sizes = {}
    for tag, value in local.items():
        size = preprocess.finite(value, 'Local mesh size')
        if size < 0 or size > h:
            raise ValueError('Local size must be zero or no greater than global size.')
        sizes['face_' + tag] = size
    return h, sizes


def prepare_arrays(source, out, groups):
    """Regroup existing boundary triangles, without calling Gmsh."""
    with np.load(source, allow_pickle=False) as raw:
        expected = {key[5:] for key in raw.files if key.startswith('face_')}
        members = [str(t) for tags in groups.values() for t in tags]
        if set(members) != expected or len(members) != len(expected):
            raise ValueError('Boundary groups must cover each meshed CAD face once.')
        patches = {'patch_' + name: np.concatenate([raw['face_' + str(tag)] for tag in tags])
                   for name, tags in groups.items()}
        extras={k:raw[k] for k in ('section_nodes','section_tri','section_area','section_s','axis','diameter') if k in raw}
        np.savez(out, X=raw['X'], E=raw['E'], **patches, **extras)


def case_config(settings, bcs, out):
    cfg = preprocess.make_case({}, settings, bcs, out)
    for key in ('vtu_every', 'checkpoint_every', 'report_every'):
        value = int(settings[key])
        if value < 1:
            raise ValueError(key + ' must be at least one iteration.')
        cfg[key] = value
    from .backend_controls import case_options
    return case_options(cfg, settings)


def result_candidates(run):
    if not run:
        return []
    return sorted((Path(run)/'vtu').glob('*.vtu'),
                  key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)


def latest_complete_result(run):
    """Skip an interrupted/truncated snapshot; never fall back to the CAD mesh."""
    from .vtk_data import read_grid, scalar_names
    for p in result_candidates(run):
        try:
            if p.name=='flow_000000.vtu':continue
            # VTK XML files (including raw appended data) finish with this tag.
            with p.open('rb') as f:
                f.seek(max(0, p.stat().st_size - 4096))
                if not f.read().rstrip().endswith(b'</VTKFile>'):
                    continue
            grid = read_grid(p, None)
            if scalar_names(grid):
                return p
        except (OSError, ValueError, RuntimeError):
            continue
    return None
