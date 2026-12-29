# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional saved mesh selection. Solver and boundary settings stay in the guided workflow."""
import json
from pathlib import Path
import shutil
from PySide6.QtWidgets import QHBoxLayout,QLabel,QComboBox,QPushButton
from .mesh_presets import options,AHMED_ID,PIPE_ID,STEP_ID,SLIP_ID
from .unified_core import read,write


def attach(w):
    layout=w.pages.widget(0).widget().layout()
    line=QHBoxLayout()
    line.addWidget(QLabel('Saved mesh'))
    w.mesh_presets=QComboBox()
    w.mesh_presets.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.mesh_presets.setMinimumContentsLength(18)
    line.addWidget(w.mesh_presets,1)
    w.apply_saved=QPushButton('Load mesh')
    w.apply_saved.clicked.connect(lambda:w.guard(lambda:load(w)))
    line.addWidget(w.apply_saved)
    rescan=QPushButton('Refresh')
    rescan.clicked.connect(lambda:refresh(w))
    line.addWidget(rescan)
    layout.insertLayout(2,line)
    w.output_root.editingFinished.connect(lambda:refresh(w))
    w.pending_preset=None
    refresh(w)


def refresh(w):
    if not hasattr(w,'mesh_presets'):return
    w.mesh_presets.clear()
    entries=options(w.benchmark_id,[w.output_root.text()])
    for item in entries:
        title='Last run' if item.run else 'Included preset'
        w.mesh_presets.addItem(title+'   •   '+item.label(),item)
    if not entries:w.mesh_presets.addItem('No matching run found in the results folders')
    w.apply_saved.setEnabled(bool(entries))
    w.mesh_presets.setToolTip('Load opens a fresh project and preserves previous runs. The standard scan buttons keep their usual settings.')


def load(w):
    p=w.mesh_presets.currentData()
    if not p:return
    r=p.data
    if p.key!=w.benchmark_id:raise ValueError('Different benchmark')
    if p.key==AHMED_ID:
        w.source.setCurrentIndex(w.source.findData(r['source']))
    else:
        idx=w.method.findData(r['structured'])
        if idx<0:raise ValueError('Unsupported saved mesh method.')
        w.method.setCurrentIndex(idx)
        if p.key==PIPE_ID:w.diameter.setText(str(r['diameter']))
    w.cap.setText(str(r['cap']))
    w.pending_preset=p
    try:w.scan()
    except Exception:
        w.pending_preset=None
        raise


def apply_controls(w,r):
    if r.get('ahmed_archive'):return
    if r['structured']:
        fields=(w.counts if w.benchmark_id in (STEP_ID,SLIP_ID) else
                dict(first=w.grid_first,growth=w.grid_growth,axial=w.grid_axial,sectors=w.grid_sectors))
        for k,obj in fields.items():
            if obj is not None:obj.setText(str(r[k]))
        w.update_plan()
        return
    w.bulk_h.setText(str(r['h']))
    w.mesh_threads.setText(str(r['mesh_threads']))
    w.layer_smoothing.setText(str(r['layer_smoothing']))
    for key,field in getattr(w,'region_inputs',{}).items():
        field.setText(str(r['ahmed_sizes'][key]))
    box=r.get('box')
    w.box_enabled.setChecked(bool(box))
    if box:
        for key,field in [('lo',w.box_lo),('hi',w.box_hi)]:field.setText(','.join(map(str,box[key])))
        w.box_h.setText(str(box['h']))
    t=w.layer_table
    ids=[t.item(i,0).text() for i in range(t.rowCount())]
    if set(ids)!=set(r['layers']):raise ValueError('Saved mesh face IDs differ from the scanned geometry.')
    for i,key in enumerate(ids):
        v=r['layers'][key]
        if v['enabled'] and not t.cellWidget(i,3).isEnabled():
            raise ValueError('A saved layer needs a physical wall on '+t.item(i,1).text()+'. Check the boundary selection and load again.')
        for j,value in [(2,r['local'][key]),(4,v['first']),(5,v['layers']),(6,v['ratio'])]:
            t.item(i,j).setText(str(value))
        t.cellWidget(i,3).setChecked(v['enabled'])
    w.layer_cache=w.current_layers()


def after_scan(w,p):
    if p is None:return
    if p.data.get('ahmed_archive'):
        w.require_mesh()
        w.status.setText('Saved Ahmed A8 mesh loaded. Review the physics and boundaries.')
        return
    if p.project and (p.project/'geometry.json').is_file():
        face_labels=lambda obj:{str(f['id']):f['label'] for f in obj['faces']}
        if face_labels(read(p.project/'geometry.json'))!=face_labels(w.meta):
            raise ValueError('Saved surface names differ from this scan. No mesh was copied.')
    apply_controls(w,p.data)
    request=w.mesh_request()
    from .mesh_presets import clean_request
    if clean_request(p.key,request)!=p.data:
        raise ValueError('The scanned settings differ from the saved mesh. Review mesh controls.')
    w.mesh_key=None
    w.prepared_key=None
    if p.raw and (p.project/'mesh_report.json').is_file():
        from .mesh_presets import check_raw
        if check_raw(p):
            # Copy only mesh products. Never write through the original project.
            for name in ['raw.npz','mesh_report.json','mesh.vtu']:
                src=p.project/name
                if src.is_file():shutil.copyfile(src,w.project/name)
            if not (w.project/'mesh.vtu').is_file():
                from .unified_core import load_npz
                from .solver_adapter import write_mesh_vtu
                X,E,_=load_npz(w.project/'raw.npz')
                write_mesh_vtu(w.project/'mesh.vtu',X,E)
            write(w.project/'mesh_request.json',request)
            w.pending_mesh_key=json.dumps(request,sort_keys=True)
            w.mesh_complete()
            w.status.setText(f'Saved mesh loaded in a fresh project   •   {p.tets:,} tets. Continue to physics and patches.')
            return
    w.status.setText('Saved settings loaded. Continue to Mesh controls and generate the mesh.')
    w.mesh_info.setText('The original mesh is unavailable or has changed. Generate from the restored settings.')
