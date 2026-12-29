# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nodals_gui import schaefer as d
from nodals_gui.unified_core import write


class CylinderSurface(unittest.TestCase):
    def test_profile(self):
        c=d.settings({})
        self.assertFalse(c['normalize'])
        X,E=d.mesh.swept(c)
        F=d.mesh.exterior(X,E)['inlet']
        pts=X[F]
        area=.5*np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)
        idx=np.unique(F)
        nodes=np.searchsorted(idx,F)
        def profile(normalize):
            return d.inlet(X,F,area,np.tile([-1.,0.,0.],(len(F),1)),idx,
                           dict(profile=d.ID,normalize_flux=normalize))
        u=profile(False)
        self.assertAlmostEqual(u[:,0].max(),.45)
        y,z=X[idx,1:].T/.41
        np.testing.assert_allclose(u[:,0],.45*4*y*(1-y)*4*z*(1-z),atol=1e-14)
        self.assertFalse(u[:,1:].any())
        bulk=lambda v:area@v[nodes,0].mean(axis=1)/.41**2
        self.assertAlmostEqual(bulk(u),.19679166023924247)
        self.assertAlmostEqual(bulk(profile(True)),.2)

    def test_signs_and_shear(self):
        # Two independent flat triangles. Body normals point along +x, +y.
        # Opposite vertices are 1 m from the wall. Large normal gradients
        # must contribute nothing to the tangential shear integral.
        grad=np.zeros((2,4,3))
        grad[0,3,0]=grad[1,3,1]=1
        grad[:,0]=-grad[:,3]
        g=dict(wfaces=np.array([[0,1,2],[4,5,6]]),wowner=np.array([0,1]),
               E=np.arange(8).reshape(2,4),area=np.array([.5,.25]),
               normal=np.array([[-1.,0.,0.],[0.,-1.,0.]]),grad=grad)
        surface=d.cylinder_surface(g,np.arange(2))
        u=np.zeros((8,3))
        u[3]=[1000.,2.,-20.]
        u[7]=[3.,1000.,11.]
        p=np.array([1.,2.,3.,55.,1.,3.,5.,45.])
        press,shear=d.paper_force(surface,u,p)
        np.testing.assert_allclose(press,[-1.,-.75])
        np.testing.assert_allclose(shear,[.00075,.001])
        m=d.metrics(press,shear,[4.,5.,6.],[7.,8.,9.],.171)
        self.assertAlmostEqual(m['cd'],(-1.+.00075)/.00082)
        self.assertAlmostEqual(m['cl'],(-.75+.001)/.00082)
        self.assertAlmostEqual(m['cl'],m['pressure_cl']+m['shear_cl'])
        self.assertAlmostEqual(m['reaction_cd'],4/.00082)
        self.assertAlmostEqual(m['direct_cl'],8/.00082)
        self.assertFalse(m['cd_in_range'])
        self.assertTrue(m['dp_in_range'])

    def test_cli_redo(self):
        with tempfile.TemporaryDirectory() as t:
            project=Path(t)/'DFG_3D1Z_1'
            run=project/'run_3d1z_1'
            run.mkdir(parents=True)
            write(run/'case.json',dict(benchmark_spec=dict(id=d.ID)))
            (project/'raw.npz').touch()
            write(project/'mesh_report.json',dict(taps=[2,3],faces=dict.fromkeys(
                [*d.WALLS,'inlet','outlet']),settings=d.mesh.settings(dict(sectors=64))))
            self.assertEqual(d.saved_mesh(run),d.latest_mesh(t))
            args=['dfg','--redo-latest','--output',t,'--gpu','0']
            with patch('sys.argv',args),patch.object(d,'make_run') as make,patch.object(d,'run') as solve:
                d.main()
                cfg=make.call_args.args[2]
                self.assertEqual(make.call_args.args[0],project)
                self.assertEqual((cfg['sectors'],cfg['gpu'],cfg['mode']),(64,0,'segregated'))
                self.assertFalse(cfg['normalize'])
                solve.assert_called_once()
            self.assertTrue((run/'case.json').is_file())


if __name__=='__main__':unittest.main()
