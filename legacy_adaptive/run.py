#!/usr/bin/env python3
"""CLI for the CPU-first NodalS multiport DCC validation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import argparse,json,time,subprocess,sys
import numpy as np
from boundary_conditions import prepare,diagnostics
from dcc_geometry import setup,audit
from manifold import mesh
from vtu_output import write_vtu
ROOT=Path(__file__).resolve().parent

def config(path,refine=None,curved=False,group=False,mesh_path=None):
    c=json.loads(Path(path).read_text());bc=c['boundary_conditions']
    if mesh_path:
        if refine is not None or curved or group:raise ValueError('Mesh import cannot be combined with generated geometry flags')
        with np.load(mesh_path,allow_pickle=False) as z:
            X,E=z['X'],z['E'];patches={k[7:]:z[k] for k in z.files if k.startswith('patch__')}
    else:
        X,E,patches=mesh(c['refine'] if refine is None else refine,c.get('curved',False) or curved)
    if group:
        a,b=bc.pop('inlet_left'),bc.pop('inlet_right')
        if a!=b:raise ValueError('Grouped test requires identical inlet specifications')
        bc['both_inlets']=a;patches['both_inlets']=np.vstack([patches.pop('inlet_left'),patches.pop('inlet_right')])
        a=bc.pop('outlet_1');b=bc.pop('outlet_2');d=bc.pop('outlet_3')
        if not a==b==d:raise ValueError('Grouped outlets require identical specifications')
        bc['all_outlets']=a;patches['all_outlets']=np.vstack([patches.pop('outlet_1'),patches.pop('outlet_2'),patches.pop('outlet_3')])
    m=prepare(X,E,patches,bc);c.update(inlet_k=float(m['inlet_k_nodes'].mean()),inlet_tau=float(m['inlet_tau_nodes'].mean()),start='plug')
    return c,m

def write(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()));tmp.replace(path)

def pvd(out):
    import xml.etree.ElementTree as ET
    root=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian');col=ET.SubElement(root,'Collection')
    for p in sorted((out/'vtu').glob('flow_*.vtu')):ET.SubElement(col,'DataSet',timestep=str(int(p.stem.split('_')[-1])),group='',part='0',file='vtu/'+p.name)
    tmp=out/'flow.tmp';ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(out/'flow.pvd')

def parser():
    p=argparse.ArgumentParser();p.add_argument('case',nargs='?',default=str(ROOT/'manifold.case'));p.add_argument('--refine',type=int);p.add_argument('--curved',action='store_true');p.add_argument('--group',action='store_true');p.add_argument('--check',action='store_true');p.add_argument('--steps',type=int);p.add_argument('--report',type=int);p.add_argument('--out',type=Path);p.add_argument('--metric',choices=['invariant','legacy'],default='invariant');p.add_argument('--mesh',type=Path);p.add_argument('--backend',choices=['cpu','gpu'],default='cpu');p.add_argument('--gpu',type=int,default=0);return p

def main():
    p=parser();a=p.parse_args()
    if a.backend=='gpu':
        subprocess.run([sys.executable,str(ROOT/'gpu'/'run_gpu.py'),*sys.argv[1:]],check=True);return
    if a.refine is not None and a.refine<1:p.error('Positive refinement required')
    c,m=config(a.case,a.refine,a.curved,a.group,a.mesh);g=setup(m);geo=audit(g)
    d=diagnostics(m,g,m['inlet_velocity'],np.zeros(g.n));print('Mesh',g.n,'nodes',len(g.E),'tets',flush=True)
    print('DCC geometry',geo,flush=True)
    for r in d['ports']:print('PORT',r,flush=True)
    for r in d['ports']:
        if r['type']=='plug_normal':assert np.isclose(r['flux'],r['target_flux'],rtol=1e-12,atol=1e-14)
    if a.check:return
    from cpu_solver import Test
    subprocess.run(['make','-j2','build/'+a.metric+'.so','build/libdistance.so'],cwd=ROOT,check=True)
    steps=a.steps if a.steps is not None else c['steps'];report=a.report if a.report is not None else c['report_every'];vtu=c['vtu_every']
    if min(steps,report)<1:raise ValueError('Positive steps and report')
    out=(a.out or ROOT/'results'/time.strftime('%Y%m%d_%H%M%S')).resolve();out.mkdir(parents=True,exist_ok=False);write(out/'case.json',c);write(out/'geometry.json',geo)
    print('OUTPUT',out,flush=True);s=Test(m,c,a.metric);base=None;history=[]
    def save(it):
        np.savez_compressed(out/'checkpoint.tmp.npz',X=g.X,E=g.E,u=s.U,p=s.p,k=s.K,tau=s.T,nut=s.nt,it=it);(out/'checkpoint.tmp.npz').replace(out/'checkpoint.npz')
        write_vtu(out/'vtu'/f'flow_{it:06d}.vtu',g.X,g.E,s.U,s.p,s.K,s.T,s.nt,g.owner,g.opp,g.normals,True,dcc_plan=g);pvd(out)
    if vtu:save(0)
    # LITESOLVE_A_M2_CONTROL
    accept_path=os.environ.get("LITESOLVE_ACCEPT_FILE")
    start=time.perf_counter()
    for it in range(1,steps+1):
        row=s.step(it);row.update(seconds=time.perf_counter()-start)
        accepted=bool(accept_path and os.path.isfile(accept_path))
        if it==1 or it%report==0 or it==steps or accepted:
            row.update(s.report());base=base or (max(row['mom_abs'],1e-30),max(row['cont_abs'],1e-30));row.update(mom_rel=row['mom_abs']/base[0],cont_rel=row['cont_abs']/base[1]);print(f"it {it:5d} | mom {row['mom_rel']:.3e} cont {row['cont_rel']:.3e} | flux {row['flux_error_pct']:+.4f}% | y+ {row['yplus']:.2f} | PCG {row['pcg']} | {row['seconds']:.2f}s",flush=True)
            for r in row['ports']:print(f"  {r['name']}#{r['component']} Q={r['flux']:+.7e} m3/s p={r['pressure']:+.5g} m2/s2",flush=True)
        history.append(row)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')
        if accepted:row['user_accepted']=True
        if vtu and (it%vtu==0 or it==steps or accepted):save(it)
        if accepted:
            print('USER ACCEPTED CYCLE',it,flush=True);break
    write(out/'result.json',history[-1]);print('FINAL',out,flush=True)
if __name__=='__main__':main()
