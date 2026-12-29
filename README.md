# <img src="windows/LiteSolve-A.svg" width="48" alt=""> LiteSolve-A for Windows x64 · Beta

LiteSolve-A runs steady k–τ SST RANS on native Windows x64. **Stepwise** and **Expert** set up custom problems. **RANS benchmarks** contains the six reference cases from LiteSolve-A commit 79492af6aae64a45cb7e186e5627090bb37b6946. Start with [START-HERE.txt](START-HERE.txt) for prerequisites and setup.

[Download the Windows branch ZIP](https://github.com/JD63021/LiteSolve-A/archive/refs/heads/windows.zip) · [Linux and other workflows](https://github.com/JD63021/LiteSolve-A/tree/main)

## <img src="windows/Install-LiteSolve-A.svg" width="34" alt=""> First run

1. Extract the **entire ZIP** into a short writable folder. Close LiteSolve-A. Double-click **Setup-Windows.cmd** and choose **Check and install**. Follow the console prompts. The installer checks Python 3.11–3.13 x64, isolated Python wheels, MSVC 2022, the Windows SDK, Microsoft MPI runtime and SDK, NVIDIA driver and CUDA compiler, and ParaView. You can use CPU MPI or an NVIDIA GPU independently. A functioning driver with a missing compiler triggers a separate toolkit offer. Setup offers an optional desktop shortcut.
2. **Check-Windows.cmd** checks installed components and exercises menu, preparation and synthetic checkpoint paths without running a flow solve. The large Ahmed mesh can take time to validate.
3. Open **LiteSolve-A.exe** and choose a workflow. In **Physics & solver**, select **CPU MPI SIMPLE** and a core count, or choose **GPU PERF13 SIMPLE**, **GPU PERF10 SIMPLE** or **GPU PERF10 FGMRES + SIMPLE** and a device index. The first GPU launch builds the selected engine. Use **Build-GPU.cmd** for PERF13 or **Build-PERF10.cmd** for PERF10 to prebuild for GPU 0.
4. For a reference case, open **RANS benchmarks** and choose the 50D pipe, Sudo 90° elbow, Choi 180° bend, Ahmed body, wide Vogel–Eaton step or 3H step with slip sides. Scan the geometry, review boundary groups, create or load the mesh, then choose **Prepare editable case**. Select **Start solve** when ready.
5. Use the live benchmark viewer to follow completed checkpoints. **Stop solve** targets the current launch. Completed snapshots remain available. In **Solve & results**, open the result directory or select the solution in ParaView. If needed, the app offers to install ParaView or locate paraview.exe. Use **Install-ParaView.cmd** to install just the viewer.

## Custom geometry and mesh workflows

**Stepwise** checks each page before advancing. **Expert** exposes the same six pages as tabs. Each workflow remembers its own settings while the window stays open. Finish or stop the active job before switching workflows.

1. In **Geometry**, scan a cylinder or one closed STEP/BREP fluid solid. Alternatively, load a named MSH or NPZ mesh with one connected fluid region and complete boundary coverage. MSH files need named physical surfaces. NPZ files need X, E and one face_ array per boundary, with zero-based indices. Use scale 0.001 for mesh coordinates in millimetres.
2. Choose the native solver, fluid properties and numerical settings. The benchmark menu presets apply only to benchmarks.
3. Select faces in the 3D view or table, assign a group name and set each group's type. Give each inlet an inward bulk speed in m/s. The solver uses area-weighted nodal normals and normalizes the integrated flux over each named inlet. All inlets share k and ω. All outlets have zero traction. Include a physical wall with the BF3 centroid wall treatment. Check the default values before preparing.
4. For CAD and cylinders, choose bulk and local sizes, optional wall layers and box refinement. Generate the mesh. An imported mesh is already fixed.
5. Choose **Prepare editable case** and check the reported area and inward flow for each inlet. The project contains model.case, boundary_report.json and a numbered mesh snapshot. Prepare again after changing solver or boundary settings.
6. In **Solve & results**, start or stop the run, follow residuals, open ParaView or integrate saved results by original face or assigned group.

## Build a fluid volume in Stepwise

FreeCAD is optional. On a working installation, run **Install-FreeCAD.cmd** to detect it or accept the WinGet prompt. For a custom installation use **FreeCAD…** in the editor to locate FreeCADCmd.exe. FreeCAD runs in its own process. The solver, benchmarks and existing file import paths work independently.

1. Open **Stepwise → Geometry → Create geometry…**. The first design is a 300 mm long, 50 mm diameter header with two opposed 25 mm inlets and six 14 mm outlets at 45 mm pitch. The inlet ends are at X = ±220 mm. The six outlets run along +Z to 100 mm, starting at X = −112.5 mm. The preview builds automatically when FreeCAD is detected.
2. On **Features**, edit the dimensions in **mm** or choose **New**. Add or cut cylinders, boxes or tapered pipes. The axis sets the direction of a cylinder or taper. Enter a copy count and a pitch vector for a linear pattern. Use **Far end** to label the end of each copy automatically. The solid represents fluid, so intersecting pipes are added. A cut removes fluid.
3. Choose **Build / update** after edits. Drag to orbit and scroll to zoom. Click a face or use the **Faces** table. **Edit source feature** opens the dimensions when the face belongs to one feature. For a pattern this changes all copies. To assign a boundary, select one or more rows with Ctrl or Shift, enter a group name, choose the role and click **Assign selected faces**. LiteSolve matches manual assignments by surface type, centre and area when you rebuild. Review unmatched assignments before continuing.
4. Choose **Use in Stepwise → Next**. The geometry is already scanned. Each build gets its own project folder with design.json, Fluid.FCStd and Fluid.step. To revise a design later, choose **Open…** in the editor and select design.json. Changes made in a separate FreeCAD session can be imported as a new STEP.
5. Review the new project's boundary values. The editor starts with 10 m/s inlet speeds, shared turbulence values based on 5% intensity, and zero outlet traction. The example starts with a bulk size of 0.0035 m. Choose wall resolution and layers for your problem before meshing. A rebuild starts a new mesh and boundary setup. Earlier projects remain on disk.

## Installing or repairing individual components

| Command | What it checks |
| --- | --- |
| Setup-Windows.cmd | Python, GUI, compiler, SDKs, solvers, optional viewer and shortcuts |
| Repair-CPU.cmd | MSVC, Microsoft MPI runtime, SDK, CPU worker |
| Repair-GPU.cmd | NVIDIA display driver, GPU 0, nvcc, CUDA headers and a compile/link check |
| Install-ParaView.cmd | ParaView desktop viewer |

A working CUDA Toolkit is reused. If the CUDA check fails, the installer offers [CUDA Toolkit 12.9.1](https://developer.nvidia.com/cuda-12-9-1-download-archive). Choose **Custom** to keep a newer display driver. When the driver is missing, install it from [NVIDIA](https://www.nvidia.com/en-us/drivers/) and rerun setup. Microsoft MPI, CUDA Toolkit and ParaView downloads are checked against pinned hashes before their installers open. Setup can reuse a matching installer in Downloads. For a custom toolkit, set **NVCC** to its full compiler path. LiteSolve-A changes the compiler search path only for the build process.

The first entry point is a Windows command file. The setup window, repair shortcut and application use the tetrahedron icons in [windows](windows). Windows builds the launcher locally. Rerun setup after moving the folder or updating the source.

## Changing pipe Reynolds number

The target control belongs to **RANS benchmarks → Turbulent smooth circular pipe**. In a custom cylinder, set the speed directly in **Boundary patches**. Its initial speed assumes Re 100,000 at the default viscosity. Changing viscosity leaves the specified speed unchanged.

Use **Target Reynolds number** before or after scanning. Entering 1M, 1000000 or 1e6 selects the same target. Re or viscosity changes reset the speed, k and ω from the inlet model. For custom turbulence, edit the boundary table afterwards. Editing bulk speed also updates the displayed Re.

At 0.0889 m diameter and 1.460735e-5 m²/s kinematic viscosity, Re 1,000,000 requires about 164.312 m/s. For target centroid y⁺ 100, the recommended first wall height is about 0.000932 m. Gmsh layers are optional. Enable **Layer on** for the wall if using the height. The estimate does not change the mesh. Regenerate if you change the mesh settings, then prepare again. The review page and solve log show the prepared Re. The Moody viewer measures Re from the saved flow.

## Solver details

**Physics & solver** has separate controls for steady outer relaxation and SIMPLE pressure relaxation. Pressure relaxation scales both the pressure correction and its associated velocity correction. In coupled PERF10 it applies to the two startup iterations. The default is 0.3 on PERF10. After a change, prepare the editable case again.

The CPU route uses one Microsoft MPI rank per requested core. It retains local forward Gauss–Seidel updates, compact Schur multiplication, automatic narrow indices, mixed or double precision AMG and double precision PCG. Measured Windows RAM is the sum of process working sets. Shared pages can be counted more than once. Compare with summed resident sizes on Linux, where PSS has different accounting.

Under **Edit sweeps, PCG and AMG…**, change momentum, k and τ independently. Default counts are 2/2/2. Pressure PCG uses one V-cycle per iteration and stops at the larger of the absolute tolerance and the relative tolerance times the initial residual norm. Defaults are RTOL 0.1, ATOL 0 and a 60-iteration cap. Each level uses matching pre- and post-sweeps, starting at 1/1. L0 is the finest. The coarsest solve is direct. Prepare again after editing the controls. Existing meshes can be reused.

PERF13 uses the existing FP32 resident GPU solver and its own validated 2/2/2 sweeps and pressure RTOL 0.1. Its algorithm settings are separate from the MPI controls. GPU memory sampling may be unavailable under Windows display drivers. Native startup checks include the wall-state test and a small CPU/GPU assembly comparison before solving. Select the device by its nvidia-smi index. Switch devices between runs if the GPUs require different CUDA architectures.

PERF10 uses FP64 global fields and matrices, mixed precision assembly, invariant Bazilevs stabilization and symmetric degree-6 wall quadrature. Its coupled option starts with two SIMPLE iterations, then uses FGMRES with SIMPLE preconditioning. See [PERF10-WINDOWS.txt](PERF10-WINDOWS.txt) for build and run instructions.

The Linux assembled solvers, laminar and transient runs, and adaptive workflow remain outside this Windows preview. Structured mesh options and the included Ahmed A8 volume can be used without the optional layer plugin. For Gmsh layer insertion select a Gmsh 5 interpreter supporting the BoundaryLayer plugin and its setNumbers API. Ordinary Gmsh tetrahedra do not require that feature.

## Troubleshooting

- If the executable is missing, use **LiteSolve-A.cmd** for a console launch once the Python dependencies are installed. The CPU worker requires the runtime and SDK installations listed in START-HERE.txt. The GPU route needs the C++ and CUDA tools.
- If setup cannot locate MSVC, check the **Desktop development with C++** workload and run setup from an x64 Native Tools Command Prompt for Visual Studio 2022. In that same prompt, run **set LITESOLVE_SIMD=off** to select the portable MSVC build if you need to diagnose a Clang problem. Keep this setting when launching from the prompt.
- To target an RTX 3060 explicitly, run **set CUDA_ARCH=sm_86** in Command Prompt before running **Build-GPU.cmd** and launching. Otherwise the builder detects the target automatically. The CUDA Toolkit must support the selected GPU and host compiler.
- Use a writable local folder. If a build cannot replace an in-use DLL, close active sessions before retrying. The CPU and GPU build directories are separate. Re-run **Setup-Windows.cmd** after a compiler installation or update.
- The application uses local projects and does not publish your runs. Logs are saved alongside the setup scripts and in the case directories. Check paths before sharing a log.

## Verification and licensing

The dependency tests use isolated files, simulated compilers and simulated installer responses. Windows compilation, desktop integration and numerical performance need local verification. Setup runs no CFD cases.

See [COPYING](COPYING) and the notices in [licenses](licenses). The native Windows additions are distributed under GPL-3.0-or-later. Microsoft MPI, Visual Studio, Python, NVIDIA CUDA and other runtime dependencies are obtained separately.
