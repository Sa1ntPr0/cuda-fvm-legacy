# CUDAFVM - CFD Solver & Mesh Generator/Editor
### CUDA-accelerated, 2D, compressible, explicit, FVM solver
This repository contains a legacy version of my independently developed GPU-accelerated CFD solver and mesh generator. 
It is a research and educational prototype, with an emphasis on numerical methods, GPU implementation and 
interactive visualisation.

The project originated as a Jupyter notebook and retains a largely monolithic architecture. 
Refactoring was initiated but is currently on hold. Systematic verification and validation remain limited.

## Requirements
> Tested on **Windows 10**, **CUDA 11.8 runtime**, Python 3.9, RTX 2070 Max-Q (compute capability 7.5).\
> GPU: **NVIDIA GPU** with **[compute capability ≥ 5.0](https://developer.nvidia.com/cuda-gpus)**.\
> OS: **Windows** (Linux/macOS not supported yet).\
> Driver: NVIDIA driver compatible with **CUDA 11.8**.\
> Installed via **conda**: `cupy=11.3.0` pulls `cudatoolkit=11.8` automatically (no standalone CUDA Toolkit required).

>**Security note: Configuration and project files may contain executable Python expressions. 
>Only open files from trusted sources. The expression evaluation mechanism is not sandboxed.**

## Install & Run
### Installation with Anaconda
```bash
conda env create -f CUDA_FVM_environment.yml
```
### Check the installation
```bash
conda activate CUDA_FVM
python Program/check_cuda.py
```
You should see CUDA runtime version 11080, CUDA driver version>CUDA runtime version and a list of your GPUs.\
If you don't have a standalone CUDA Toolkit, you are going to see ```UserWarning: CUDA path could not be detected```. It's **safe** to ignore as long as you have a **valid CUDA runtime** version.
### Run Mesh Generator/Editor
```bash
conda activate CUDA_FVM
cd Program
python MesherGUI.py
```
### Run Solver
```bash
conda activate CUDA_FVM
cd Program
python ComputeGUI_new.py
```
**Example meshes**

The NACA0012_249k.7z and NetMesh.7z archives in the Meshes directory must be extracted into the same directory before loading the corresponding solver configurations.
Run the solver from the Program directory, as shown above, since the provided configuration files use relative mesh paths.

## Functionality
### Mesh Generator:
- Basic shapes: point, line, rectangle, circle, arc
- Parametric curves
- Groups
- Shape visibility control
- Length/curvature based point distribution on the boundaries
- Inflation layers
- Triangular mesh
- Mesh refinement areas
- Precise mesh control: move nodes, create new nodes, swap faces
- Mesh statistics: elements numbers, volumes, lengths, aspect ratio, volume ratio, edge ratio, max angle, skewness, element quality, orthogonal quality
- Statistics based cell selection

<p align="center">
    <a href="media/NACA0012_249k/mesh_editor.PNG"><img src="media/NACA0012_249k/mesh_editor.PNG" width="100%"></a><br>
    <em>Mesh editor GUI</em>
</p>

### CFD Solver:
- CUDA based
- Compressible
- Explicit (multiple Runge-Kutta time integration options)
- Finite volume
- Real-time fields visualisation with ability to zoom in and edit colormap settings
- Real-time line integrals on boundaries with real-time chart plotting
- Video capture
- Riemann solvers: Roe / Exact Godunov
- Entropy fix with Roe: Turkel/Harten-Hyman/No
- Low Mach regime option with Turkel entropy fix
- Vacuum resolver option with Exact Godunov convective solver
- Viscous flow supported
- Interactive mode: change boundary conditions during computation
- Batch mode: more fast and efficient way to compute with no gpu-cpu interactions within the batch
- Time-dependent boundary conditions
- Coordinate-dependent initial conditions
- Load initial conditions from result file with possible interpolation between different meshes
- Pseudo-transient computation mode for steady flows

<p align="center">
    <a href="media/NACA0012_249k/solver_gui.PNG"><img src="media/NACA0012_249k/solver_gui.PNG" width="100%"></a><br>
    <em>Solver GUI</em>
</p>

## Performance (laptop RTX 2070 Max-Q)
### Mesh size/performance data
All data is obtained using triangular mesh, Roe(Turkel) or Godunov(with vacuum) convective solver, No visualisation, JST-5 RK method.
Throughput is defined as the number of mesh cells multiplied by the number of complete time iterations per second. Each JST-5 iteration includes five stages.

| Mesh size [cells] | inviscid Roe [iter/s] | inviscid Godunov [iter/s] | viscous Roe [iter/s] | inviscid Roe [cells/s] | inviscid Godunov [cells/s] | viscous Roe [cells/s] |
|------------------:|----------------------:|--------------------------:|---------------------:|-----------------------:|---------------------------:|----------------------:|
|              4314 |                 13376 |                      7988 |                 8899 |                 5.77e7 |                     3.45e7 |                3.84e7 |
|             93492 |                  3132 |                      1723 |                 1478 |                 2.92e8 |                     1.61e8 |                1.38e8 |
|            213337 |                  1479 |                       966 |                  675 |                 3.16e8 |                     2.06e8 |                1.44e8 |
|           1858968 |                   210 |                       129 |                   89 |                 3.90e8 |                     2.39e8 |                1.65e8 |

<p align="center">
    <a href="media/Performance/performance_meshsize.PNG"><img src="media/Performance/performance_meshsize.PNG" width="60%"></a><br>
    <em>cells/s (batch=1000, JST-5)</em>
</p>

### Nvidia Nsight profiler data (triangular mesh, 1858968 cells, Roe(Turkel), inviscid)
| Kernel name         | time [μs] |   time [%] | Compute (SM) Throughput [%] | Memory Throughput [%] |      FLOP/s | Arithmetic Intensity [FLOP/byte] |
|---------------------|----------:|-----------:|----------------------------:|----------------------:|------------:|---------------------------------:|
| CreateBoundsCUDA    |      8.03 |   0.152815 |                        0.06 |                  1.04 |    26394422 |                             0.04 |
| ComputeTimeStep     |    144.58 |  2.7514311 |                       25.88 |                 79.85 | 6.81478E+11 |                             2.25 |
| find_minimum_kernel |     78.34 |  1.4908501 |                        9.71 |                  27.2 |           0 |                                0 |
| AdjustDT            |      3.62 |  0.0688904 |                        0.01 |                  6.79 |     3042035 |                                0 |
| LoopFaces (×5)      |    2366.4 | 45.0337982 |                       68.87 |                 65.28 | 2.22234E+12 |                             8.89 |
| UpdateU (×5)        |   2653.75 | 50.5022152 |                       13.03 |                 82.64 | 1.47106E+11 |                             0.46 |


Most time of a typical iteration on device is occupied by **LoopFaces** and **UpdateU** kernels.  
`LoopFaces`, as the name suggests, loops over all faces and computes numerical fluxes, so it is responsible for almost all the FLOPs.

- **LoopFaces.** Arithmetic intensity ≈ **8.89 FLOP/byte**, which is **below** the roofline crossover for this GPU (PeakFLOPs / PeakTraffic ≈ **10.6 FLOP/byte** on RTX 2070 Max-Q). The roofline analysis suggests that memory throughput is a major performance constraint. The kernel needs conservative flow variables and other fields stored per cell of an **unstructured** mesh, so it performs a lot of **uncoalesced** global memory accesses, which limits achieved memory throughput (≈ **65%** of peak on used device).

- **UpdateU.** This kernel updates conservative variables using fluxes computed by `LoopFaces`. Its FP32 pipelines are under-utilized due to low arithmetic intensity (≈ **0.46**), but the memory access pattern is more **coalesced**, which leads to a decent ~**82.6%** of peak memory throughput.

**Takeaway.** Considering all the facts, both main kernels are fairly well-optimized within the constraints of unstructured access. There is still headroom, but roofline analysis indicates the primary limit is memory traffic rather than compute.

### Potential improvements (future work)

- **Preprocess arrays for locality & coalescing.** Reindex cells/faces (e.g. space-filling curves like Hilbert/Morton). This can reduce uncoalesced loads. With the current ~**73.7%** average memory throughput, the bandwidth-only upper bound is ≈ **+35.7%**, and likely less in practice.

- **Kernel fusion with coloring.** It is tempting to merge `LoopFaces` and `UpdateU` to reduce memory traffic (some arrays are read in both), but a naive fusion would cause race conditions because of the unstructured mesh. **Face coloring** can enable safe partial fusion/update of disjoint sets at the cost of architectural complexity.

- **Occupancy tuning.** Reduce branch divergence on boundary faces (separate boundary kernels). Considering low percentage of boundary faces that won't result in high performance gains.

> Note: the presented numbers target **triangular mesh, Roe solver, inviscid** mode. Other modes (viscous flow, different Riemann solvers) were not tuned to the same extent.


<p align="center">
    <a href="media/Performance/LoopFaces_roofline.PNG"><img src="media/Performance/LoopFaces_roofline.PNG" width="100%"></a><br>
    <em>LoopFaces floating point operations roofline</em>
</p>

## Media examples
### NACA0012 ($\alpha=3°$, $Re=\infty$)

<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/P.gif"><img src="media/NACA0012_249k/P.gif" width="100%"></a><br>
            <em>Pressure field, M<sub>∞</sub>=0.4→1.19</em>
        </td>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/M.gif"><img src="media/NACA0012_249k/M.gif" width="100%"></a><br>
            <em>Mach field, M<sub>∞</sub>=0.4->1.19</em>
        </td>
    </tr>
</table>

|   M |    Vabs |           u |           v |          Cd |          Cl | lower shock, x/c | upper shock, x/c | bow shock, x/c |
|----:|--------:|------------:|------------:|------------:|------------:|:----------------:|:----------------:|:--------------:|
| 0.1 | 34.1565 |  34.1096897 | 1.787613089 |  0.00741672 | 0.340033005 |        -         |        -         |       -        |
| 0.2 |  68.313 | 68.21937941 | 3.575226179 | 0.007323405 | 0.346724639 |        -         |        -         |       -        |
| 0.4 | 136.626 | 136.4387588 | 7.150452357 | 0.007428519 | 0.374383551 |        -         |        -         |       -        |

<details>
  <summary><strong>Show whole table</strong></summary>

|    M |      Vabs |           u |           v |          Cd |          Cl | lower shock, x/c | upper shock, x/c | bow shock, x/c |
|-----:|----------:|------------:|------------:|------------:|------------:|:----------------:|:----------------:|:--------------:|
|  0.1 |   34.1565 |  34.1096897 | 1.787613089 |  0.00741672 | 0.340033005 |        -         |        -         |       -        |
|  0.2 |    68.313 | 68.21937941 | 3.575226179 | 0.007323405 | 0.346724639 |        -         |        -         |       -        |
|  0.4 |   136.626 | 136.4387588 | 7.150452357 | 0.007428519 | 0.374383551 |        -         |        -         |       -        |
|  0.6 |   204.939 | 204.6581382 | 10.72567854 | 0.008014137 | 0.446548486 |        -         |        -         |       -        |
| 0.65 | 222.01725 | 221.7129831 | 11.61948508 | 0.008463651 | 0.485599172 |        -         |   0.149801587    |       -        |
|  0.7 |  239.0955 | 238.7678279 | 12.51329163 | 0.014436967 | 0.533180661 |        -         |   0.333333333    |       -        |
| 0.76 |  259.5894 | 259.2336417 | 13.58585948 |  0.04057739 | 0.626337626 |        -         |   0.569444444    |       -        |
| 0.77 | 263.00505 | 262.6446107 | 13.76462079 | 0.047605705 | 0.652326599 |        -         |   0.612103175    |       -        |
| 0.78 |  266.4207 | 266.0555797 |  13.9433821 | 0.055481944 | 0.681877381 |        -         |   0.659722222    |       -        |
| 0.79 | 269.83635 | 269.4665487 | 14.12214341 | 0.064040919 | 0.712248223 |        -         |    0.70734127    |       -        |
|  0.8 |   273.252 | 272.8775176 | 14.30090471 | 0.073293711 | 0.744233468 |        -         |   0.754960317    |       -        |
| 0.81 | 276.66765 | 276.2884866 | 14.47966602 | 0.083013653 |  0.77505411 |        -         |   0.804563492    |       -        |
| 0.82 |  280.0833 | 279.6994556 | 14.65842733 | 0.091887758 | 0.794022373 |        -         |   0.848214286    |       -        |
| 0.83 | 283.49895 | 283.1104245 | 14.83718864 | 0.099529776 | 0.799558573 |        -         |   0.887896825    |       -        |
| 0.84 |  286.9146 | 286.5213935 | 15.01594995 | 0.105479058 | 0.788291169 |        -         |   0.922619048    |       -        |
| 0.85 | 290.33025 | 289.9323625 | 15.19471126 |  0.10974437 | 0.759041806 |   0.463293651    |   0.947420635    |       -        |
| 0.86 |  293.7459 | 293.3433315 | 15.37347257 | 0.112682235 | 0.707621688 |   0.566468254    |   0.966269841    |       -        |
| 0.87 | 297.16155 | 296.7543004 | 15.55223388 | 0.115072331 | 0.629896921 |   0.678571429    |   0.978174603    |       -        |
| 0.88 |  300.5772 | 300.1652694 | 15.73099519 | 0.118434076 | 0.521957152 |   0.802579365    |   0.983134921    |       -        |
| 0.89 | 303.99285 | 303.5762384 |  15.9097565 | 0.124665721 | 0.395422474 |   0.927579365    |   0.987103175    |       -        |
|  0.9 |  307.4085 | 306.9872073 |  16.0885178 |  0.13230555 | 0.324114503 |        1         |        1         |       -        |
| 0.91 | 310.82415 | 310.3981763 | 16.26727911 | 0.130949295 | 0.312232215 |        1         |        1         |       -        |
| 0.92 |  314.2398 | 313.8091453 | 16.44604042 | 0.129606948 | 0.302676272 |        1         |        1         |       -        |
| 0.93 | 317.65545 | 317.2201142 | 16.62480173 | 0.128298148 | 0.295081081 |        1         |        1         |       -        |
| 0.94 |  321.0711 | 320.6310832 | 16.80356304 | 0.127023151 | 0.288878764 |        1         |        1         |       -        |
| 0.95 | 324.48675 | 324.0420522 | 16.98232435 |  0.12578965 | 0.283862632 |        1         |        1         |       -        |
| 0.96 |  327.9024 | 327.4530212 | 17.16108566 |  0.12460489 | 0.279885667 |        1         |        1         |       -        |
| 0.97 | 331.31805 | 330.8639901 | 17.33984697 | 0.123473956 | 0.276737182 |        1         |        1         |       -        |
| 0.98 |  334.7337 | 334.2749591 | 17.51860828 | 0.122392368 | 0.273988383 |        1         |        1         |       -        |
| 0.99 | 338.14935 | 337.6859281 | 17.69736958 | 0.121354874 | 0.271392622 |        1         |        1         |       -        |
|    1 |   341.565 |  341.096897 | 17.87613089 | 0.120351591 | 0.268652488 |        1         |        1         |       -        |
| 1.01 | 344.98065 |  344.507866 |  18.0548922 | 0.119399138 | 0.266317478 |        1         |        1         |       -        |
| 1.05 | 358.64325 | 358.1517419 | 18.76993744 | 0.115893137 | 0.258555625 |        1         |        1         |  -6.051587302  |
|  1.1 |  375.7215 | 375.2065867 | 19.66374398 | 0.112614292 | 0.247659701 |        1         |        1         |  -1.686507937  |
|  1.2 |   409.878 | 409.3162764 | 21.45135707 | 0.109144415 | 0.223028969 |        1         |        1         |  -0.486111111  |
|  1.5 |  512.3475 | 511.6453456 | 26.81419634 | 0.105124983 | 0.162082444 |        1         |        1         |  -0.092261905  |
|    2 |    683.13 | 682.1937941 | 35.75226179 | 0.094491732 | 0.113301485 |        1         |        1         |  -0.030753968  |

</details>


<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/Cl.PNG"><img src="media/NACA0012_249k/Cl.PNG" width="100%"></a><br>
            <em>C<sub>l</sub></em>
        </td>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/Cd.PNG"><img src="media/NACA0012_249k/Cd.PNG" width="100%"></a><br>
            <em>C<sub>d</sub></em>
        </td>
    </tr>
</table>



<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/up_down_shock.PNG"><img src="media/NACA0012_249k/up_down_shock.PNG" width="100%"></a><br>
            <em>Position of the upper and lower shock waves depending on the Mach number, x/c</em>
        </td>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/bow_shock.PNG"><img src="media/NACA0012_249k/bow_shock.PNG" width="100%"></a><br>
            <em>Position of the bow shock wave depending on the Mach number, x/c</em>
        </td>
    </tr>
</table>

<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/NACA0012_249k/mesh.PNG"><img src="media/NACA0012_249k/mesh.PNG" width="100%"></a><br>
            <em>Mesh near the airfoil</em>
        </td>
        <td align="left" width="50%">
            <p>- Mesh parameters and statistics:</p>
            <p>- Calculation domain - circle with a radius of 50c</p>
            <p>- Cell size within r<1.5c near the airfoil is <0.01c</p>
            <p>- Cell size in wake is <0.005c</p>
            <p>- Cell size on the airfoil wall is <0.002c with ~0.001c on the LE and TE</p>
            <p>- k=1.12</p>
            <p>- 249k cells</p>
        </td>
    </tr>
</table>





###  Cylinder - Kármán vortex street ($Re=177$, $M_\infty=0.026$, Diameter $D=3\times10^{-4} m$, $U_\infty=9 \frac{m}{s}$)


<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/micro_cylinder/Vabs.gif"><img src="media/micro_cylinder/Vabs.gif" width="100%"></a><br>
            <em>Velocity absolute value, m/s<br> 
            The resulting value of St=0.173</em>
        </td>
        <td align="center" width="50%">
            <a href="media/micro_cylinder/v.gif"><img src="media/micro_cylinder/v.gif" width="100%"></a><br>
            <em>Velocity vertical component, m/s<br> 
            The resulting value of St=0.173</em>
        </td>
    </tr>
</table>

<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/micro_cylinder/stream1.png"><img src="media/micro_cylinder/stream1.png" width="100%"></a><br>
            <em>Streamlines near the cylinder</em>
        </td>
        <td align="center" width="50%">
            <a href="media/micro_cylinder/Q0.1.PNG"><img src="media/micro_cylinder/Q0.1.PNG" width="100%"></a><br>
            <em>Normalised on (U<sub>∞</sub>/D)<sup>2</sup> Q-criterion > 0.1</em>
        </td>
    </tr>
</table>

<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/micro_cylinder/mesh.PNG"><img src="media/micro_cylinder/mesh.PNG" width="100%"></a><br>
            <em>Mesh</em>
        </td>
        <td align="left" width="50%">
            <p>- Mesh parameters and statistics:</p>
            <p>- Calculation domain - rectangle  (-15D,30D)x(-15D,15D) and cylinder at (0,0)</p>
            <p>- Cell size in rectangle (-2.5D,10D)x(-2.5D,2.5D) is ~0.0123D</p>
            <p>- 19 inflation layers with y<sub>1</sub>=0.0023 and k=1.1</p>
            <p>- 360 points on the cylinder surface</p>
            <p>- k=1.08</p>
            <p>- 620k cells</p>
        </td>
    </tr>
</table>


###  Other
<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/adt/M.gif"><img src="media/adt/M.gif" width="100%"></a><br>
            <em>Pulsed supersonic wind tunnel. Mach field.</em>
        </td>
        <td align="center" width="50%">
            <a href="media/adt/P.gif"><img src="media/adt/P.gif" width="100%"></a><br>
            <em>Pulsed supersonic wind tunnel. Pressure field [Pa].</em>
        </td>
    </tr>
</table>

<table>
    <tr>
        <td align="center" width="50%">
            <a href="media/Net/Vabs.gif"><img src="media/Net/Vabs.gif" width="100%"></a><br>
            <em>Explosion in the box. Absolute velocity field [m/s].</em>
        </td>
        <td align="center" width="50%">
            <a href="media/Net/P.gif"><img src="media/Net/P.gif" width="100%"></a><br>
            <em>Explosion in the box. Pressure field [Pa].</em>
        </td>
    </tr>
</table>
