# SPDX-License-Identifier: GPL-3.0-or-later
"""Checkpoint handoff tests using the same temporary-file rename as both solvers."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nodals_gui import live_benchmark as live, unified_benchmark as pipe
from nodals_gui.unified_core import read,write
from test_benchmark import fixture


class LiveTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir=Path(tmp.name)
        mesh,self.cp,cfg=fixture()
        cfg['mesh']='mesh.npz'
        np.savez(self.run_dir/'mesh.npz',**mesh)
        write(self.run_dir/'case.json',cfg)
        self.tmp=self.run_dir/'checkpoint.tmp.npz'
        self.path=self.run_dir/'checkpoint.npz'
        self.reports=self.run_dir/'benchmark_live'

    def publish(self,step=10,factor=1.):
        np.savez(self.tmp,**dict(self.cp,it=step,p=self.cp['p']*factor))
        self.tmp.replace(self.path)

    def snapshot(self):
        ticket=live.snapshot(self.run_dir,pipe.PIPE_ID)
        dest=self.reports/ticket['folder']
        self.assertEqual(read(dest/'snapshot.json'),ticket)
        data=read(dest/'moody_sections.json')
        self.assertEqual(ticket['step'],data['checkpoint_step'])
        return ticket,data

    def test_wait_for_publication_and_reject_wrong_kind(self):
        np.savez(self.tmp,**self.cp)
        self.assertIsNone(live.revision(self.run_dir)[0])
        with self.assertRaises(FileNotFoundError):self.snapshot()
        self.tmp.replace(self.path)
        with self.assertRaisesRegex(ValueError,'matching'):
            live.snapshot(self.run_dir,pipe.SUDO_ID)
        self.assertFalse(self.reports.exists())

    def test_checkpoint_replaced_during_lazy_read(self):
        self.publish()
        write(self.run_dir/'result.json',dict(steps=20,converged=True,yp=70.))
        write(self.run_dir/'history.json',[dict(it=10,yp=42.),dict(it=20,yp=70.)])
        before=live.revision(self.run_dir)
        compute=pipe.compute
        def swap(*args):
            # The reader has read it, but has yet to access pressure or velocity.
            self.publish(20,1.2)
            return compute(*args)
        with patch.object(pipe,'compute',side_effect=swap):
            old,d1=self.snapshot()
        new,d2=self.snapshot()
        self.assertEqual(old['revision'],before)
        self.assertEqual(new['revision'],live.revision(self.run_dir))
        self.assertNotEqual(old['folder'],new['folder'])
        self.assertEqual((old['step'],new['step']),(10,20))
        self.assertFalse(old['final'] or d1['converged'])
        self.assertTrue(new['final'] and d2['converged'])
        self.assertEqual(d1['reported_centroid_yplus'],42.)
        self.assertEqual(d2['reported_centroid_yplus'],70.)
        for s in d1['sections']:self.assertAlmostEqual(s['error_pct'],0.,places=8)
        for s in d2['sections']:self.assertAlmostEqual(s['error_pct'],20.,places=8)

    def test_late_results_and_isolated_reports(self):
        self.publish()
        sentinel=self.run_dir/'moody_sections.json'
        sentinel.write_text('untouched')
        initial,data=self.snapshot()
        self.assertFalse(data['converged'])
        self.assertEqual(self.snapshot()[0],initial)
        self.assertEqual(len(list(self.reports.iterdir())),1)
        (self.run_dir/'result.json').write_text('{"steps":')
        (self.run_dir/'history.json').write_text('[')
        self.assertFalse(self.snapshot()[0]['final'])
        write(self.run_dir/'result.json',dict(steps=10,converged=False))
        done,data=self.snapshot()
        self.assertEqual(done['revision'][0],initial['revision'][0])
        self.assertTrue(done['final'])
        self.assertFalse(data['converged'])
        self.assertEqual(sentinel.read_text(),'untouched')
        self.assertFalse(any(x.name.startswith('.') for x in self.reports.iterdir()))

    def test_failed_report_is_never_published(self):
        self.publish()
        with patch.object(pipe,'write_report',side_effect=OSError('disk error')):
            with self.assertRaisesRegex(OSError,'disk error'):self.snapshot()
        self.assertFalse(list(self.reports.iterdir()))
        self.assertTrue(self.path.exists())
        self.assertEqual(self.snapshot()[0]['step'],10)
