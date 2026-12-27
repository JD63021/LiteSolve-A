"""Signed floor traction on each rectangular surface strip. x=0 at the step."""
import numpy as np

def crossings(x,y):
    neg=np.flatnonzero(y<0)
    if not len(neg):return []
    out=[]
    for j in neg:
        if j+1>=len(x) or y[j+1]<0:continue
        h=j+1
        while h<len(x) and y[h]==0:h+=1
        if h==len(x) or y[h]<0:continue
        out.append(float(x[j]-y[j]*(x[h]-x[j])/(y[h]-y[j])))
    return out

def crossing(x,y):
    candidates=crossings(x,y)
    return candidates[-1] if candidates and y[-1]>0 else None

class FloorProbe:
    def __init__(self,m):
        xyz=m['X'][m['wall_faces']]
        self.floor=np.all(xyz[:,:,1]==0,axis=1)
        self.faces=m["wall_faces"][self.floor]
        tri=xyz[self.floor];mid=tri.mean(1)
        xs=m['xs'];xs=xs[xs>=0];zs=m['zs']
        self.x=(xs[:-1]+xs[1:])/2
        self.z=(zs[:-1]+zs[1:])/2
        self.shape=len(self.x),len(self.z)
        self.iz=np.argsort(abs(self.z))[:2]
        self.bin=(np.searchsorted(xs,mid[:,0])-1)*len(self.z)+np.searchsorted(zs,mid[:,2])-1
        self.area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        self.a=np.bincount(self.bin,weights=self.area).reshape(self.shape)
        if not np.allclose(self.a,np.outer(np.diff(xs),np.diff(zs))):raise ValueError('incomplete floor bins')
    def grid(self,values):
        return np.bincount(self.bin,weights=self.area*values[self.floor]).reshape(self.shape)/self.a
    def wall_grid(self,ux):
        means=(self.dcc_ux if hasattr(self,'dcc_ux') else ux[self.faces]).mean(1)
        return np.bincount(self.bin,weights=self.area*means).reshape(self.shape)/self.a
    def averages(self,g):
        return (np.average(g[:,self.iz],weights=self.a[:,self.iz],axis=1),
                np.average(g,weights=self.a,axis=1))
    def values(self,w):
        cf=self.grid(2*w[:,5]*w[:,0])
        if not np.all(np.isfinite(cf)):raise RuntimeError('nonfinite floor tractions')
        centre=np.average(cf[:,self.iz],weights=self.a[:,self.iz],axis=1)
        span=np.average(cf,weights=self.a,axis=1)
        return cf,centre,span
    def sample(self,w):
        cf,centre,span=self.values(w)
        return dict(centre_H=crossing(self.x,centre),span_H=crossing(self.x,span),
            centre_crossings=crossings(self.x,centre),span_crossings=crossings(self.x,span),
            min_floor_cf=float(np.min(span)),floor_mean_yplus=float(np.average(w[self.floor,6],weights=self.area)),
            floor_pct_in_30_50=float(100*np.average((w[self.floor,6]>=30)&(w[self.floor,6]<=50),weights=self.area)))

def wall_line(X,F,u):
    # Exact z=0 intersection vertices of the P1 trace on arbitrary floor triangles.
    edges=np.unique(np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    a,b=edges.T
    za,zb=X[a,2],X[b,2]
    m=(za*zb<0)
    t=za[m]/(za[m]-zb[m])
    k=np.unique(F);k=k[X[k,2]==0]
    x=np.r_[X[k,0],(1-t)*X[a[m],0]+t*X[b[m],0]]
    y=np.r_[u[k],(1-t)*u[a[m]]+t*u[b[m]]]
    order=x.argsort()
    return x[order],y[order]

def compare_wall(out,probe,X,ux,w,it,H,ref):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cf,c,s=probe.values(w)
    if hasattr(probe,'dcc_ux'):
        # z=0 coincides with floor edges. Average the incident one-sided
        # edge endpoint values at each original BF3 centreline sample.
        mask=np.abs(X[probe.faces,2])<1e-12
        edges=mask & (mask.sum(1)==2)[:,None]
        xx=X[probe.faces,0][edges]
        xs,index=np.unique(xx,return_inverse=True)
        if len(xs)!=len(probe.x)+1:raise ValueError('Missing floor centreline edges')
        line=(xs,np.bincount(index,weights=probe.dcc_ux[edges])/np.bincount(index))
    else:
        line=wall_line(X,probe.faces,ux)
    entries=[('Traction',probe.x,c,s),('Centroid velocity',probe.x,*probe.averages(probe.grid(w[:,0]))),
        ('FEM wall velocity',probe.x,*probe.averages(probe.wall_grid(ux))),
        ('FEM wall at z=0',*line,None)]
    fig,axs=plt.subplots(2,1,sharex=True,figsize=(10,7),layout='constrained')
    data={}
    print(f'Reattachment | negative to positive | central band ±{2*abs(probe.z[probe.iz[0]]):.5g}H except direct z=0 line')
    print('Method                 mid/H   mid cm   error %  span/H    all midspan crossings in H')
    with (out/'estimates.csv').open('w',newline='') as fil,(out/'crossing_profiles.csv').open('w',newline='') as pf:
        wr=csv.writer(fil);pw=csv.writer(pf)
        wr.writerow(['iteration','method','mid_H','mid_cm','delta_cm','error_pct','span_H','all_mid_H'])
        pw.writerow(['method','x_H','centre','span'])
        for i,(name,x,y,span) in enumerate(entries):
            r=crossing(x,y);allr=crossings(x,y)
            rs=None if span is None else crossing(x,span)
            cm=None if r is None else r*H
            er=None if r is None else 100*(r/ref-1)
            wr.writerow([it,name,r,cm,None if cm is None else cm-ref*H,er,rs,allr])
            pw.writerows((name,xx,yy,None if span is None else span[k]) for k,(xx,yy) in enumerate(zip(x,y)))
            data[name]=dict(mid_H=r,span_H=rs,mid_cm=cm,error_pct=er,all_mid_H=allr)
            print(f'{name:19}',*[f'{v:8.4f}' if v is not None else '      --' for v in (r,cm,er,rs)],np.round(allr,4))
            ax=axs[int(i>0)]
            color=['#1c506d','#ad571e','#098570','#7351a1'][i]
            ax.plot(x,y,color=color,label=name,lw=1.8,ls='--' if i==3 else '-')
            if r is not None:ax.plot(r,0,'o',mfc='white',mec=color,mew=1.8)
    for i,ax in enumerate(axs):
        ax.axhline(0,lw=.8,color='gray')
        ax.axvline(ref,color='#b8392b',ls=':',label='Experiment')
        ax.grid(alpha=.23)
        ax.set_ylabel('Signed skin friction' if i==0 else 'Velocity / reference speed')
        ax.legend(ncol=2,fontsize=9)
    axs[1].set_xlabel('Distance downstream, x/H')
    axs[0].set_xlim(0, min(25,max(12,max([d['mid_H'] or 0 for d in data.values()])+1)))
    fig.suptitle(f'Vogel–Eaton floor  |  Reattachment at step {it:,}')
    fig.savefig(out/'crossings.png',dpi=150)
    plt.close(fig)
    return data
