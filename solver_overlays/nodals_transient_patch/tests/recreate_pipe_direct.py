import numpy as np
import sys
from scipy.spatial import Delaunay
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from unified.transient_assembly import Assembly
from unified.transient import march
from unified.ports_normal import normal_values
from test_transient import Direct
nr,nz=4,40;R=.5
qxy=[[0.,0.]]
for j in range(1,nr+1):
    theta=np.linspace(0,np.pi/2,2*j+1);xy=R*j/nr*np.c_[np.cos(theta),np.sin(theta)];xy[0,1]=0.;xy[-1,0]=0.;qxy.extend(xy)
qxy=np.array(qxy);qt=np.sort(Delaunay(qxy).simplices,axis=1);xy=[];lookup={};tri=[]
for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
    ids=[]
    for v in qxy*[sx,sy]:
        key=tuple(np.round(v/R,13))
        if key not in lookup:lookup[key]=len(xy);xy.append(v)
        ids.append(lookup[key])
    tri.extend(np.array(ids)[qt])
xy=np.array(xy);tri=np.array(tri,np.int32);ns=len(xy);z=np.linspace(0,20,nz+1);X=np.c_[np.tile(xy,(nz+1,1)),np.repeat(z,ns)];E=[]
for j in range(nz):
    a,b,c=(tri+j*ns).T;A,B,C=a+ns,b+ns,c+ns;E.extend([np.c_[a,b,c,C],np.c_[a,b,B,C],np.c_[a,A,B,C]])
E=np.concatenate(E).astype(np.int32);n=len(X);f=np.sort(E[:,[[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1);f,count=np.unique(f,axis=0,return_counts=True);f=f[count==1];inlet=f[(f<ns).all(1)];out=f[(f>=nz*ns).all(1)];walls=f[~((f<ns).all(1)|(f>=nz*ns).all(1))];area=np.linalg.norm(np.cross(X[inlet[:,1]]-X[inlet[:,0]],X[inlet[:,2]]-X[inlet[:,0]]),axis=1)/2
nodes=np.unique(inlet);w=np.unique(walls);bc=np.zeros_like(X);bc[nodes]=normal_values(X,inlet,area,np.tile([0.,0.,-1.],(len(area),1)),nodes,dict(speed_m_s=.2,normalize_flux=True),w);free=np.setdiff1d(np.arange(n),np.union1d(nodes,w));uf=np.concatenate([free+a*n for a in range(3)]);bc=bc.T.ravel();mesh=dict(X=X,E=E,inlet_faces=inlet,outlet_faces=out);ass=Assembly(X,E,'cpu',ROOT/'build')
print('PIPE',n,len(E),len(uf),flush=True);area0=area.sum();ids=np.arange(n).reshape(-1,ns);area_tri=np.linalg.norm(np.cross(X[tri[:,1]]-X[tri[:,0]],X[tri[:,2]]-X[tri[:,0]]),axis=1)/2
cfg=dict(nu=.01,graddiv=1.,supg=1.,pspg=1.,time_scheme='bdf2',dt=5.,n_steps=10,picard_rtol=1e-3,picard_maxiter=25,picard_atol=1e-10,fgmres_rtol=1e-3,transient_relaxation=1.)
records=[]
def accept(r,u,p,*_):
    um=np.sum(u.reshape(3,n)[2,ids][:,tri].mean(2)*area_tri,axis=1)/area0;pm=np.sum(p[ids][:,tri].mean(2)*area_tri,axis=1)/area0;r['dp']=float(pm[0]-pm[-1]);r['outlet_flux_error_pct']=float(100*(um[-1]/.2-1));r['center_bulk']=float(u[2*n+ids[len(ids)//2,np.argmin(np.linalg.norm(xy,axis=1))]]/.2);r['gradient']=float(-np.polyfit(z[(z>=8)&(z<=16)],pm[(z>=8)&(z<=16)],1)[0]);records.append(r.copy());print('PIPE_RESULT',r['it'],r['dp'],r['center_bulk'],r['gradient'],r['outlet_flux_error_pct'],flush=True)
march(ass,Direct(),cfg,bc,uf,np.zeros(3*n),mesh,accept);print('PIPE_DONE',records[-1],flush=True)
