# SPDX-License-Identifier: GPL-3.0-or-later
"""Plain-data geometry recipes and stable boundary matching. CAD dimensions in mm."""
import math
import re
from copy import deepcopy

KINDS={'Cylinder':('length','diameter'), 'Cone':('length','diameter','end_diameter'),
       'Box':('length','width','height')}
ROLES=('wall','inlet','outlet')


def feature(name='Pipe',**values):
    f=dict(name=name,kind='Cylinder',operation='Add',base=[0.,0.,0.],direction=[1.,0.,0.],
           length=100.,diameter=25.,end_diameter=12.,width=30.,height=30.,
           count=1,pitch=[45.,0.,0.],cap='wall')
    f.update(values)
    return f


def manifold():
    return dict(version=1,units='mm',features=[
        feature('Header',base=[-150,0,0],length=300,diameter=50),
        feature('inlet_left',base=[-120,0,0],direction=[-1,0,0],cap='inlet'),
        feature('inlet_right',base=[120,0,0],cap='inlet'),
        feature('outlet',base=[-112.5,0,0],direction=[0,0,1],diameter=14,
                count=6,pitch=[45,0,0],cap='outlet')],overrides=[])


def check_name(name):
    if not isinstance(name,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,69}',name):
        raise ValueError('Use a name starting with a letter, with letters, digits or underscores only.')
    return name


def number(x):
    if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1.e8:
        raise ValueError('Enter finite dimensions, coordinates and directions.')
    return float(x)


def vector(x):
    if not isinstance(x,list) or len(x)!=3:
        raise ValueError('Expected three coordinates.')
    return [number(v) for v in x]


def validate(data):
    if not isinstance(data,dict) or data.get('version')!=1 or data.get('units')!='mm':
        raise ValueError('Open a LiteSolve-A design JSON in millimetres.')
    features=data.get('features')
    if not isinstance(features,list) or not 1<=len(features)<=100:
        raise ValueError('Use between 1 and 100 features.')
    result=dict(version=1,units='mm',features=[],overrides=[])
    names=set()
    labels=set()
    total=0
    for i,item in enumerate(features):
        if not isinstance(item,dict) or set(item)!=set(feature()):
            raise ValueError(f'Invalid fields on feature {i+1}.')
        f=deepcopy(item)
        name=check_name(f['name'])
        if name.lower() in names:
            raise ValueError('Duplicate feature name '+name)
        names.add(name.lower())
        if f['kind'] not in KINDS or f['operation'] not in ('Add','Cut') or f['cap'] not in ROLES:
            raise ValueError('Invalid feature type, operation or cap on '+name)
        if i==0 and f['operation']!='Add':
            raise ValueError('The first feature must add fluid.')
        for key in ('base','direction','pitch'):
            f[key]=vector(f[key])
        if f['kind']!='Box' and math.hypot(*f['direction'])<1.e-12:
            raise ValueError('Set a nonzero axis for '+name)
        for key in ('length','diameter','end_diameter','width','height'):
            f[key]=number(f[key])
            if key in KINDS[f['kind']] and f[key]<=0:
                raise ValueError(f'Enter a positive {key} for {name}.')
        if f['kind']=='Cone' and f['diameter']==f['end_diameter']:
            raise ValueError('Use a cylinder for equal diameters.')
        if f['operation']=='Cut' and f['cap']!='wall':
            raise ValueError('Select the exposed port after cutting on the Faces tab.')
        n=f['count']
        if type(n) is not int or not 1<=n<=100 or (n>1 and math.hypot(*f['pitch'])==0):
            raise ValueError('Use 1–100 copies and set a nonzero pitch for a pattern.')
        total+=n
        if total>250:
            raise ValueError('This editor accepts up to 250 solids including copies.')
        for j in range(n):
            label=copy_name(f,j).lower()
            if label in labels:
                raise ValueError('Duplicate pattern name '+label)
            labels.add(label)
        result['features'].append(f)
    overrides=data.get('overrides',[])
    if not isinstance(overrides,list) or len(overrides)>5000:
        raise ValueError('Invalid face assignments.')
    for a in overrides:
        if not isinstance(a,dict) or a.get('role') not in ROLES or not isinstance(a.get('type'),str):
            raise ValueError('Invalid face assignment.')
        result['overrides'].append(dict(type=a['type'],center=vector(a['center']),area=number(a['area']),
                                        group=check_name(a['group']),role=a['role']))
    return result


def copy_name(f,j):
    return f['name'] if f['count']==1 else f"{f['name']}_{j+1}"


def caps(recipe):
    for f in recipe['features']:
        if f['cap']=='wall':
            continue
        if f['kind']=='Box':
            delta=[f['length'],f['width']/2,f['height']/2]
            area=f['width']*f['height']
        else:
            delta=[d*f['length']/math.hypot(*f['direction']) for d in f['direction']]
            area=math.pi*(f['end_diameter' if f['kind']=='Cone' else 'diameter']/2)**2
        for j in range(f['count']):
            center=[.001*(b+j*p+d) for b,p,d in zip(f['base'],f['pitch'],delta)]
            yield dict(type='Plane',center=center,area=area*1.e-6,group=copy_name(f,j),role=f['cap'])


def assignment(face,group,role):
    return dict(type=face['type'],center=face['center'],area=face['area'],group=check_name(group),role=role)


def matches(face,a):
    return (face['type']==a['type'] and math.dist(face['center'],a['center'])<1.e-7
            and math.isclose(face['area'],a['area'],rel_tol=1.e-6,abs_tol=1.e-14))


def label_faces(meta,recipe):
    """Gmsh can renumber faces on rebuild. Never reapply a port by index."""
    faces=meta['faces']
    for face in faces:
        face.update(label='walls',suggested='wall')
    missing=[]
    for rules in (caps(recipe),recipe['overrides']):
        used=set()
        for a in rules:
            candidates=[face for face in faces if matches(face,a)]
            if len(candidates)!=1 or candidates[0]['id'] in used:
                missing.append(a['group'])
                continue
            f=candidates[0]
            used.add(f['id'])
            f.update(label=a['group'],suggested=a['role'])
    return missing


def validate_groups(meta):
    groups={}
    for f in meta['faces']:
        name,role=f['label'],f['suggested']
        if groups.setdefault(name,role)!=role:
            raise ValueError(f'{name} has conflicting boundary types. Choose a different group name.')
    return groups


def source_feature(recipe,points_m):
    """Return the shared feature index when a whole face lies on a single primitive.

    A boolean can merge coplanar surfaces. Do not guess when there are
    multiple matches. This is used for navigation only, never for BCs.
    """
    import numpy as np
    points=np.asarray(points_m,dtype=float)*1000.
    tol=1.e-4  # millimetres
    def on_surface(f,q):
        if f['kind']=='Box':
            extent=np.array([f['length'],f['width'],f['height']])
            return (np.all(q>=-tol) and np.all(q<=extent+tol)
                    and (np.any(np.all(abs(q)<=tol,axis=0)) or
                         np.any(np.all(abs(q-extent)<=tol,axis=0))))
        d=np.asarray(f['direction'])/math.hypot(*f['direction'])
        t=np.sum(q*d,axis=1)
        if t.min() < -tol or t.max()>f['length']+tol:
            return False
        r=np.linalg.norm(q-t[:,None]*d,axis=1)
        radius=f['diameter']/2
        end=f['end_diameter']/2 if f['kind']=='Cone' else radius
        if np.all(abs(t)<=tol):
            return r.max()<=radius+tol
        if np.all(abs(t-f['length'])<=tol):
            return r.max()<=end+tol
        return np.all(abs(r-(radius+(end-radius)*t/f['length']))<=tol)

    matches=[i for i,f in enumerate(recipe['features'])
             if any(on_surface(f,points-f['base']-j*np.asarray(f['pitch'])) for j in range(f['count']))]
    return matches[0] if len(matches)==1 else None
