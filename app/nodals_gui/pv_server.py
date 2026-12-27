"""Optional local ParaView/Trame renderer. Run ONLY in ParaView's environment.
SPDX-License-Identifier: MIT
"""
import argparse
import math
import time
from pathlib import Path
import sys


def options():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--density', type=float)
    return p.parse_args()


def main():
    args = options()
    # Do not allow application options to be interpreted as Trame flags.
    sys.argv[:] = [sys.argv[0]]
    from paraview import simple as pv
    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageLayout
    from trame.widgets import vuetify3 as v3, paraview as pvw
    src = pv.XMLUnstructuredGridReader(FileName=[str(args.data.resolve())])
    src.UpdatePipeline()
    if not src.GetDataInformation().GetNumberOfCells():
        raise ValueError('No cells in selected VTU')
    if args.density is not None and math.isfinite(args.density) and args.density > 0 and 'p_Pa' not in src.PointData.keys():
        pn = next((n for n in ('p_kinematic', 'p') if n in src.PointData.keys()), None)
        if pn:
            calc = pv.Calculator(Input=src); calc.ResultArrayName = 'p_Pa'; calc.Function = f'{args.density:.17g}*{pn}'; calc.UpdatePipeline(); src = calc
    vector = next((n for n in ('U_P1','U') if n in src.PointData.keys()), None)
    if vector and 'speed_m_s' not in src.PointData.keys():
        calc = pv.Calculator(Input=src); calc.ResultArrayName='speed_m_s'; calc.Function=f'mag({vector})'; calc.UpdatePipeline(); src=calc
    view = pv.GetActiveViewOrCreate('RenderView')
    if hasattr(view, 'UseColorPaletteForBackground'): view.UseColorPaletteForBackground=0
    view.Background=[0.12,0.15,0.20]
    bounds=src.GetDataInformation().GetBounds()
    fields={'Solid color':None}
    for assoc,data in [('POINTS',src.PointData),('CELLS',src.CellData)]:
        for name in data.keys():
            a=data[name]
            if a.GetNumberOfComponents()==1:
                fields[f'{name} ({assoc.lower()})']=(assoc,name)
    initial=next((f'{n} (points)' for n in ('T','speed_m_s','p_Pa','U_magnitude') if f'{n} (points)' in fields), 'Solid color')
    if initial=='Solid color' and 'material_id (cells)' in fields: initial='material_id (cells)'
    has_regions='material_id' in src.CellData.keys()
    server=get_server(client_type='vue3');state=server.state;ctrl=server.controller
    state.update(dict(field=initial, mode='Surface', region='All regions', axis='Z', fraction=.5,
                      opacity=1., palette='Cool to Warm', status=args.data.name, contour_value=0.))
    active=[];rep=None;filtered=[];signature=None
    def update_pipeline(**_):
        nonlocal rep,signature
        try:
            key=(state.region,state.mode,state.axis if state.mode in ("Slice","Clip") else None,float(state.fraction) if state.mode in ("Slice","Clip") else None,state.field if state.mode=="Contour" else None,float(state.contour_value) if state.mode=="Contour" else 0.)
            if not (0 <= float(state.fraction) <= 1 and .05 <= float(state.opacity) <= 1):raise ValueError("Plane position or opacity outside range")
            if state.mode=="Contour" and not math.isfinite(key[-1]):raise ValueError("Contour value must be finite")
            # Rebuild only when a geometric filter changes. All filters remain in server memory.
            if signature!=key:
                if rep is not None:
                    rep.SetScalarBarVisibility(view,False);pv.Hide(active[-1],view);rep=None
                for obj in reversed(filtered):pv.Delete(obj)
                filtered.clear();active[:]=[src]
                cur=src
                if has_regions and state.region!='All regions':
                    t=pv.Threshold(Input=cur);t.Scalars=['CELLS','material_id'];idx=['Hot fluid','Cold fluid','Solid'].index(state.region)
                    if hasattr(t,'LowerThreshold'):t.LowerThreshold=idx;t.UpperThreshold=idx;t.ThresholdMethod='Between'
                    else:t.ThresholdRange=[idx,idx]
                    filtered.append(t);cur=t
                ax='XYZ'.index(state.axis);normal=[0.,0.,0.];normal[ax]=1.
                origin=[(bounds[2*j]+bounds[2*j+1])/2 for j in range(3)];origin[ax]=bounds[2*ax]+float(state.fraction)*(bounds[2*ax+1]-bounds[2*ax])
                if state.mode=='Slice':
                    f=pv.Slice(Input=cur);f.SliceType='Plane';f.SliceType.Origin=origin;f.SliceType.Normal=normal;filtered.append(f);cur=f
                elif state.mode=='Clip':
                    f=pv.Clip(Input=cur);f.ClipType='Plane';f.ClipType.Origin=origin;f.ClipType.Normal=normal;filtered.append(f);cur=f
                elif state.mode=='Contour':
                    field=fields.get(state.field)
                    if not field or field[0]!='POINTS':raise ValueError('Contour needs a point scalar such as T or speed_m_s.')
                    f=pv.Contour(Input=cur);f.ContourBy=list(field);f.Isosurfaces=[float(state.contour_value)];filtered.append(f);cur=f
                cur.UpdatePipeline();active.append(cur);rep=pv.Show(cur,view);signature=key
            rep.Representation='Surface With Edges' if state.mode=='Surface with edges' else 'Surface'
            rep.Opacity=float(state.opacity)
            field=fields.get(state.field)
            if field:
                pv.ColorBy(rep,field);lut=pv.GetColorTransferFunction(field[1]);lut.ApplyPreset(state.palette,True)
                rep.RescaleTransferFunctionToDataRange(True,False);rep.SetScalarBarVisibility(view,True)
            else:
                rep.SetScalarBarVisibility(view,False);pv.ColorBy(rep,None)
            pv.Render(view);state.status=f'{args.data.name} — {state.mode}'
            if ctrl.view_update.exists():ctrl.view_update()
        except Exception as e:
            signature=None;state.status=f'Visualization error: {e}';print(state.status,flush=True)
    def save_png():
        try:
            path=args.data.resolve().parent/f'paraview_{time.time_ns()}.png'
            pv.SaveScreenshot(str(path),view,ImageResolution=[1600,1000]);state.status=f'Saved {path}'
        except Exception as e:state.status=f'Screenshot error: {e}'
    def reset():
        pv.ResetCamera(view);pv.Render(view);ctrl.view_update()
    update_pipeline()
    if rep is None:raise RuntimeError(state.status)
    pv.ResetCamera(view);pv.Render(view)
    with SinglePageLayout(server) as layout:
        layout.title.set_text('LiteSolve · ParaView')
        with layout.toolbar:
            v3.VSpacer();v3.VBtn('Reset camera',click=reset,variant='outlined');v3.VBtn('Save PNG',click=save_png,variant='outlined')
        with layout.content:
            with v3.VContainer(fluid=True,classes='pa-2 fill-height d-flex flex-column'):
                with v3.VRow(dense=True,classes='flex-grow-0'):
                    for title,key,items in [('Color by','field',list(fields)),('Display','mode',['Surface','Surface with edges','Slice','Clip','Contour']),('Region','region',['All regions','Hot fluid','Cold fluid','Solid'] if has_regions else ['All regions']),('Axis','axis',['X','Y','Z']),('Color map','palette',['Cool to Warm','Viridis (matplotlib)','Inferno (matplotlib)','Grayscale'])]:
                        with v3.VCol(cols=12,sm=6,md=4,lg=2):v3.VSelect(label=title,v_model=(key,),items=items,density='compact',hide_details=True)
                with v3.VRow(dense=True,classes='flex-grow-0'):
                    with v3.VCol(cols=12,md=5):v3.VSlider(label='Plane position',v_model=('fraction',),min=0,max=1,step=.01,thumb_label=True,hide_details=True)
                    with v3.VCol(cols=12,md=4):v3.VSlider(label='Opacity',v_model=('opacity',),min=.05,max=1,step=.05,hide_details=True)
                    with v3.VCol(cols=12,md=3):v3.VTextField(label='Contour value',v_model=('contour_value',),type='number',density='compact',hide_details=True)
                v3.VAlert(text=('status',),density='compact',variant='tonal',classes='my-1 flex-grow-0')
                with v3.VSheet(classes='flex-grow-1',style='min-height: 260px; position: relative;'):
                    remote=pvw.VtkRemoteView(view,interactive_ratio=1,style='width:100%;height:100%;position:absolute;')
                    ctrl.view_update=remote.update
    state.change('field','mode','region','axis','fraction','opacity','palette','contour_value')(update_pipeline)
    @ctrl.add('on_server_ready')
    def ready(**_):
        print(f'LITESOLVE_PV_READY {server.port}',flush=True)
    server.start(host='127.0.0.1',port=0,open_browser=False,timeout=0,show_connection_info=False)


if __name__=='__main__':main()
