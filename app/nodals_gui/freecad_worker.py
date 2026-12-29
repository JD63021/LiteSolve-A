# SPDX-License-Identifier: GPL-3.0-or-later
"""Run exclusively under FreeCADCmd. The input is data, never user code."""
import json
import os
from pathlib import Path
import traceback


def build(folder):
    import FreeCAD as App
    import Part
    recipe=json.loads((folder/'design.json').read_text(encoding='utf-8'))
    doc=App.newDocument('FluidDesign')
    solid=None
    pending=[]

    def combine(objects):
        if len(objects)==1:
            return objects[0]
        fused=doc.addObject('Part::MultiFuse','FluidUnion')
        fused.Shapes=objects
        fused.Refine=True
        return fused

    for f in recipe['features']:
        items=[]
        for j in range(f['count']):
            obj=doc.addObject('Part::'+f['kind'],'Feature')
            obj.Label=f['name'] if f['count']==1 else f['name']+'_'+str(j+1)
            pos=App.Vector(*[v+j*d for v,d in zip(f['base'],f['pitch'])])
            if f['kind']=='Box':
                obj.Length=f['length']
                obj.Width=f['width']
                obj.Height=f['height']
                rot=App.Rotation()
            else:
                obj.Height=f['length']
                rot=App.Rotation(App.Vector(0,0,1),App.Vector(*f['direction']))
                if f['kind']=='Cylinder':
                    obj.Radius=f['diameter']/2
                else:
                    obj.Radius1=f['diameter']/2
                    obj.Radius2=f['end_diameter']/2
            obj.Placement=App.Placement(pos,rot)
            items.append(obj)
        if f['operation']=='Add':
            pending.extend(items)
        else:
            base=combine(pending)
            tool=combine(items)
            doc.recompute()
            solid=doc.addObject('Part::Cut','FluidCut')
            solid.Base=base
            solid.Tool=tool
            solid.Refine=True
            doc.recompute()
            if solid.Shape.isNull() or solid.Shape.Volume>=base.Shape.Volume:
                raise ValueError('Cut removes no fluid or failed on '+f['name'])
            pending=[solid]
    solid=combine(pending)
    doc.recompute()
    shape=solid.Shape
    if (shape.isNull() or not shape.isValid() or len(shape.Solids)!=1 or
            not shape.Solids[0].isClosed() or shape.Volume<=0):
        raise ValueError('Build one connected, valid fluid solid. Check for gaps and tangent contacts.')
    for item in doc.Objects:
        if 'Visibility' in item.PropertiesList:
            item.Visibility=item==solid
    doc.recompute()
    doc.saveAs(str(folder/'Fluid.FCStd'))
    shape.exportStep(str(folder/'Fluid.step'))
    return dict(volume_mm3=shape.Volume,area_mm2=shape.Area,faces=len(shape.Faces),
                freecad='.'.join(App.Version()[:3]))


if os.environ.get('LITESOLVE_CAD_JOB'):
    directory=Path(os.environ['LITESOLVE_CAD_JOB'])
    try:
        status=build(directory)
    except Exception as exc:
        traceback.print_exc()
        status={'error':str(exc) or type(exc).__name__}
    (directory/'freecad.json').write_text(json.dumps(status),encoding='utf-8')
