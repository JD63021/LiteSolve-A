# SPDX-License-Identifier: GPL-3.0-or-later
"""P2/P1 GUI routing, affine postprocessing, and an optional CPU replay."""

import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nodals_gui.unified_core import configure, read, write
from p2p1.mesh import pairs
from p2p1.fields import Field, curvature


class TaylorHood(unittest.TestCase):
    def test_controls(self):
        bc = dict(
            inlet=dict(type="velocity_inlet", k=0.01, omega=3.0, speed_m_s=1.0),
            outlet=dict(type="pressure_outlet", pressure_Pa=2.0),
            wall=dict(type="wall_function"),
        )
        s = dict(mode="p2p1", wall="bf3", physics="rans")

        def case(**updates):
            return configure({}, dict(s, **updates), bc, "mesh.npz", "run")

        c = case()
        self.assertEqual(
            [
                c[k]
                for k in (
                    "momentum_sweeps",
                    "k_sweeps",
                    "tau_sweeps",
                    "pressure_rtol",
                    "pressure_maxiter",
                )
            ],
            [2, 2, 2, 0.1, 20],
        )
        self.assertEqual((c["graddiv"], c["supg"], c["pspg"]), (1, 0, 0))
        alt = case(p2_graddiv=0, p2_supg=0.15, p2_pspg=0.2)
        self.assertEqual((alt["graddiv"], alt["supg"], alt["pspg"]), (0, 0.15, 0.2))
        self.assertRaises(ValueError, case, p2_pspg=-1.0)
        self.assertRaises(ValueError, case, backend="cpu")
        self.assertRaises(ValueError, case, wall="dcc")

    def test_quadratic_probe_and_derivatives(self):
        x = np.vstack([np.zeros(3), np.eye(3)])
        nodes = np.vstack([x, x[pairs].mean(1)])
        # A pure edge mode has zero vertex values.
        u = np.zeros_like(nodes)
        u[:, 0] = nodes[:, 0] * nodes[:, 1]
        cp = dict(
            E2=np.arange(10)[None, :],
            E=np.arange(4)[None, :],
            X=x,
            u2=u,
            p2_bf=np.array([[0, 3, 0.0, 0.0, 0.5]]),
            p2_beta=np.ones(1),
            p2_yplus=np.ones(1),
            p2_wall_tri=np.array([[0, 1, 2]]),
        )
        field = Field(cp)
        L = np.array([0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(
            field.at(0, L, field.coefficients()), [0.06, 0, 13.5 * 0.1 * 0.2 * 0.3]
        )
        np.testing.assert_allclose(
            field.wall_values(cp["p2_wall_tri"])[2], [[1 / 12, 0, 0]]
        )
        g = np.vstack([-np.ones(3), np.eye(3)])[None, :, :]
        v, j, h = curvature(L, g, field.excess([0]), True)
        np.testing.assert_allclose(v, [[0.06, 0, 0]])
        np.testing.assert_allclose(j[0, 0], [0.3, 0.2, 0])
        np.testing.assert_allclose(h, [[0, 1 / 3, 0]])

    def test_gpu_menu(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
        except ImportError:
            self.skipTest("Qt unavailable")
        from nodals_gui.unified_launcher import ModeWorkspace
        from nodals_gui.unified_benchmark import RANS_BENCHMARKS

        app = QApplication.instance() or QApplication([])
        ui = ModeWorkspace()
        self.addCleanup(ui.close)
        with patch.object(
            QMessageBox, "critical", side_effect=AssertionError("Case failed to open")
        ):
            ui.open_mode("family/rans")
            ui.rans_solver.setCurrentIndex(ui.rans_solver.findData("p2p1"))
            for case in RANS_BENCHMARKS:
                ui.open_mode("benchmark/" + case)
                w = ui.stack.currentWidget()
                if case == "enayet_bend_90":
                    self.assertEqual(w.engine.currentData(), "p2p1")
                    self.assertEqual(w.fields["p2_pspg"].text(), "0.0")
                else:
                    s = w.get_settings()
                    self.assertEqual(s["mode"], "p2p1")
                    self.assertEqual(float(s["p2_supg"]), 0.0)
                    self.assertEqual(
                        w.solver_command(dict(resident_engine="p2p1")),
                        ["-m", "p2p1.runner"],
                    )
            for mode in ("guided", "expert"):
                ui.open_mode(mode)
                w = ui.stack.currentWidget()
                before = w.fields["relax"].text()
                for engine in ("brp0", "p2p1", "brp0", "p2p1", "resident_simple"):
                    w.mode.setCurrentIndex(w.mode.findData(engine))
                    self.assertEqual(w.get_settings()["mode"], engine)
                self.assertEqual(w.fields["relax"].text(), before)

    @unittest.skipUnless(
        os.getenv("P2_REPLAY") == "1", "set P2_REPLAY=1 for host kernels"
    )
    def test_enayet_output(self):
        from nodals_gui import enayet, enayet_report
        from p2p1.runner import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = dict(enayet.DEFAULT, circ=8, radial=3, up=3, bend=12, down=5)
            write(root / "request.json", r)
            enayet.build(root, r)
            enayet.prepare(
                root,
                dict(
                    enayet.RUN, engine="p2p1", outer=4, checkpoint=2, vtu=3, threads=2
                ),
            )
            self.assertEqual(main([str(root / "model.case"), "--host"]), 2)
            run = next(root.glob("solution_p2p1_simple_*"))
            d = read(run / "result.json")
            self.assertFalse(d["converged"])
            self.assertEqual(d["steps"], 4)
            self.assertEqual(d["pressure_misses"], 0)
            self.assertLess(d["flux"]["wall_max_corrected"], 1.0e-13)
            self.assertTrue((run / "vtu" / "flow_0000003.vtu").is_file())
            enayet_report.report(run)
            self.assertEqual(read(run / "summary75.json")["engine"], "P2/P1")


if __name__ == "__main__":
    unittest.main()
