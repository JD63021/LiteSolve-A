# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast geometry, load and GUI tests. The two real solves are in run_br_ports.sh."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brp0.example import ports
from brp0.mesh import Mesh
from nodals_gui.unified_core import read
from nodals_gui.unified_benchmark import Sections


class BRPorts(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        theta = 0.44
        c, s = np.cos(theta), np.sin(theta)
        self.rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        self.cfg = read(ports(self.root / "case", 0.02, self.rot))
        with np.load(self.cfg["mesh"]) as mesh:
            self.m = Mesh(mesh, self.cfg)

    def test_divergence_and_walls(self):
        m = self.m
        self.assertGreater(m.closed[m.F].sum(1).max(), 1)
        up = m.up.copy()
        free = np.flatnonzero(~m.fixed)
        up[free] = np.random.default_rng(12).normal(size=len(free))
        U, a, q, _ = m.field(up)
        # Integrate each face with a degree-three triangle rule and compare
        # to the divergence assembled on the *free* velocity space.
        f = m.f
        phi = np.array([[1 / 3] * 3, [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
        w = np.array([-27.0, 25.0, 25.0, 25.0]) / 48
        v = (
            phi @ U[f]
            + (27 * phi.prod(1))[None, :, None]
            * a[:, None, None]
            * m.normals[:, None, :]
        )
        integral = (np.einsum("fqj,fj->fq", v, m.normals) @ w) * m.area * m.L**2
        np.testing.assert_allclose(q, integral, atol=1e-14)
        np.testing.assert_allclose(q[m.closed], 0.0, atol=1e-14)
        np.testing.assert_allclose(
            m.B @ up[: m.n] + m.offset,
            -(integral[m.F] * m.sign).sum(1) / (m.U * m.L**2),
            atol=1e-13,
        )
        for name, speed, k, omega in [
            ("inlet_A", 0.95, 0.003, 1.6),
            ("inlet_B", 1.05, 0.005, 2.3),
        ]:
            ids = m.patches[name]
            nodes = np.unique(f[ids])
            np.testing.assert_allclose(U[nodes] @ self.rot[0], speed)
            np.testing.assert_allclose(m.k[nodes] * m.U**2, k)
            np.testing.assert_allclose(m.tau[nodes] * m.L / m.U, 1 / omega)
            self.assertAlmostEqual(q[ids].sum(), -0.25 * speed)

    def test_pressure_virtual_work_and_gauge(self):
        m = self.m
        up = np.zeros_like(m.up)
        up[: m.n] = np.where(m.fixed, 0, np.random.default_rng(7).normal(size=m.n))
        _, _, q, _ = m.field(up)
        self.assertAlmostEqual(
            up[: m.n] @ m.load,
            -0.02 * q[m.patches["outlet_B"]].sum() / (m.rho * m.U**3 * m.L**2),
        )
        for b in self.cfg["boundaries"].values():
            if b["type"] == "pressure_outlet":
                b["pressure_Pa"] += 11
        with np.load(self.cfg["mesh"]) as raw:
            other = Mesh(raw, self.cfg)
        np.testing.assert_allclose(other.load, m.load, atol=1e-13)
        np.testing.assert_allclose(other.field(up)[3] - m.field(up)[3], 11 / m.rho)

    def test_pressure_sections(self):
        m = self.m
        xyz = m.xyz @ self.rot.T
        pressure = np.floor(xyz[m.E].mean(1)[:, 0] * 4)
        sec = Sections(xyz[:, [1, 2, 0]], m.E, pressure, 1.0, cellwise=True)
        for z, expected in [(0.0, 0), (0.5, 2), (1.1, 4), (2.0, 7)]:
            section = sec.at(z)
            self.assertAlmostEqual(section["pressure_Pa"], expected)
            self.assertAlmostEqual(section["area_m2"], 1.0)


class BRWorkflow(unittest.TestCase):
    def test_selection(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("GUI dependencies unavailable")
        from nodals_gui.unified_gui import UnifiedWorkspace
        from nodals_gui.unified_launcher import ModeWorkspace
        from nodals_gui.unified_benchmark import RANS_BENCHMARKS

        app = QApplication.instance() or QApplication([])
        ui = ModeWorkspace()
        self.addCleanup(ui.close)
        ui.open_mode("family/rans")
        ui.rans_solver.setCurrentIndex(ui.rans_solver.findData("brp0"))
        for kind in RANS_BENCHMARKS:
            ui.open_mode("benchmark/" + kind)
            w = ui.stack.currentWidget()
            if kind == "enayet_bend_90":
                self.assertEqual(w.engine.currentData(), "brp0")
            else:
                self.assertEqual(w.get_settings()["mode"], "brp0")
                self.assertEqual(
                    w.solver_command(dict(resident_engine="brp0")),
                    ["-m", "brp0.runner"],
                )
        for mode in ("guided", "expert"):
            ui.open_mode(mode)
            w = ui.stack.currentWidget()
            self.assertIsInstance(w, UnifiedWorkspace)
            w.mode.setCurrentIndex(w.mode.findData("brp0"))
            s = w.get_settings()
            self.assertEqual(
                (s["backend"], s["physics"], s["scheme"], s["restart"]),
                ("gpu", "rans", "steady", "6"),
            )
            w.mode.setCurrentIndex(w.mode.findData("resident_simple"))
            self.assertTrue(w.backend.isEnabled())


if __name__ == "__main__":
    unittest.main()
