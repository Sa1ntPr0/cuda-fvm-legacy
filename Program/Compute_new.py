import numba
import time
import numpy as np
import cupy as cp
from pathlib import Path

from CUDAC_Kernels.CUDAC_Generate_ND_Kernels import create_nd_bounds_generator
from CUDAC_Kernels.CUDAC_Generate_1D_Kernels import create_1d_bounds_generator
from Mesher import (generate_poisson_disk_samplesNP_inGrid, PlotPointCloud, PlotConstraints,
                    Triang, CheckGridDel, SubDivBounds, generate_poisson_disk_samplesNP_inGrid_splited)

import __main__ as ComputeGUI
import TextExpressions

PROGRAM_DIR = Path(__file__).resolve().parent

with open(PROGRAM_DIR/'CUDAC_Kernels'/'CUDAC_General_Kernels.cu', 'r') as file:
    Module_CUDAC_general = file.read()
module_general = cp.RawModule(code=Module_CUDAC_general)
minmax_init = module_general.get_function('minmax_init')
minmax_kernel = module_general.get_function('minmax_kernel')
unpack_minmax = module_general.get_function('unpack_minmax')
from CUDAC_Kernels.CUDAC_Generate_1D_Kernels import generate_1d_compute_kernels
from CUDAC_Kernels.CUDAC_Generate_ND_Kernels import generate_nd_compute_kernels
from CUDAC_Kernels.CUDAC_Generate_Expr_Kernel import create_cuda_expression_kernel

NeighbourCells_cp, cell_centres_cp, Nodes_cp, Faces_cp, gradU, gradV, gradT, dts_cp, Res_cp, H_cp, J_Face_cp, \
        U_new, U_new_cp, face_from_cell_cp, cell_from_face_cp, L_cp, Normals_cp, Normals_sign_cp, BoundsMap_cp, \
        Bounds_cp, BFace_from_face_cp, S_cp, BoundFaces_cp, nface_of_cell_cp = [], [], [], [], [], [], [], [], [], [], \
    [], [], [], [], [], [], [], [], [], [], [], [], [], []
cells, cell_centres, boundary_faces, boundary_faces_groups, is_mixed_mesh, face_from_cell, \
    cell_from_face, face_lengths, normals, normals_signs, boundary_face_from_face, cell_areas, faces, H, neighbour_cells, nodes, nface_of_cell = [], \
    [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
num_of_components, Stp, DM, ct, stopCond, CFL, PseudoTime, Min_dt, Max_dt, Disp, TUpdate, image_capture, g, ro0, u0, \
v0, p0, is_multicomponent_flow, mu, Uinit, Mesh_boundary_conditions, BoundsMap, U_host, \
Uv, GridDim, colors, conservative_variables, Ui, U_cp, labels, Uc, Uc_device, colors_device, Uminmax_device, Uminmax, \
Uvar, window_closed, data_updated, Time, tmpT, dt, dt_real, FirstStart = 1, False, False, "", \
    0, 0.8, False, 0, 0, 1.0, False, 1.4, 1.0, 1.0, 1.0, 1.0, False, 0.0, False, [], [], [], [], [], [], \
    [], [], [], [], [], [], [], [], [], [], [], False, True, 0.0, 0.0, 1.0, 1.0, True

exp=np.exp  ######
def create_boundary_conditions(primitive_boundary_conditions, t):
    """
    :param primitive_boundary_conditions: arrays of primitive flow variables on boundary surfaces
    :param t: current time in simulation
    :return: arrays of conservative flow variables and flux variables on every triangle
    of each surface
    """
    
    if is_multicomponent_flow:
        mesh_boundary_conditions = np.zeros((len(primitive_boundary_conditions), 13 + num_of_components * 3), dtype=np.float32)
        for i in range(len(mesh_boundary_conditions)):
            if int(primitive_boundary_conditions[i][0])==0:
                ros_ = np.ones(num_of_components)
            else:
                ros_ = np.array([np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][j]})")(t)) for j in range(1, 1 + num_of_components)])
            ro_ = np.sum(ros_)
            tmp = num_of_components - 1
            u_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][2 + tmp]})")(t))
            v_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][3 + tmp]})")(t))
            p_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][4 + tmp]})")(t))
            mus_ = [np.float32(j) for j in mu]
            g_ = sum([ros_[j] / mus_[j] for j in range(num_of_components)]) / sum(
                [ros_[j] / mus_[j] / (g[j] - 1) for j in range(num_of_components)]) + 1
            E_ = p_ / (g_ - 1) / ro_ + 1 / 2 * (u_ ** 2 + v_ ** 2)

            mesh_boundary_conditions[i][0] = int(primitive_boundary_conditions[i][0])
            mesh_boundary_conditions[i][1:5] = [ro_, ro_ * u_, ro_ * v_, ro_ * E_]
            mesh_boundary_conditions[i][5:5 + num_of_components] = ros_
            mesh_boundary_conditions[i][5 + num_of_components:9 + num_of_components] = [ro_ * u_, u_ ** 2 * ro_ + p_, ro_ * u_ * v_, ro_ * u_ * (E_ + p_ / ro_)]
            mesh_boundary_conditions[i][9 + num_of_components:9 + 2 * num_of_components] = ros_ * u_
            mesh_boundary_conditions[i][9 + 2 * num_of_components:13 + 2 * num_of_components] = [ro_ * v_, ro_ * u_ * v_, v_ ** 2 * ro_ + p_,
                                                                                                 ro_ * v_ * (E_ + p_ / ro_)]
            mesh_boundary_conditions[i][13 + 2 * num_of_components:13 + 3 * num_of_components] = ros_ * v_
    else:
        mesh_boundary_conditions = np.zeros((len(primitive_boundary_conditions), 13), dtype=np.float32)
        for i in range(len(mesh_boundary_conditions)):
            if int(primitive_boundary_conditions[i][0])==0:
                ro_ = 1
            else:
                ro_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][1]})")(t) / ref_ro)
            u_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][2]})")(t) / ref_c)
            v_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][3]})")(t) / ref_c)
            p_ = np.float32(eval(f"lambda t:np.float32({primitive_boundary_conditions[i][4]})")(t) / ref_c ** 2 / ref_ro)
            g_ = np.float32(eval(f"lambda t:np.float32({g})")(t))
            E_ = p_ / (g_ - 1) / ro_ + 1 / 2 * (u_ ** 2 + v_ ** 2)
            mesh_boundary_conditions[i] = [int(primitive_boundary_conditions[i][0]), ro_, ro_ * u_, ro_ * v_, ro_ * E_,
                                           ro_ * u_, u_ ** 2 * ro_ + p_, ro_ * u_ * v_, ro_ * u_ * (E_ + p_ / ro_),
                                           ro_ * v_, ro_ * u_ * v_, v_ ** 2 * ro_ + p_, ro_ * v_ * (E_ + p_ / ro_)]
    return mesh_boundary_conditions


def create_njit_function(expression, function_name):
    """
    :param expression: expression that needs to be expressed in numba njit form
    :param function_name: name of the resulting function
    :return: @numba.njit function, called function_name
    """
    code = f"""
@numba.njit
def {function_name}(x, y):
    return {expression}
"""
    local_vars = {}
    exec(code, globals(), local_vars)
    return local_vars[function_name]


def domain_initialization():
    """
    Initializes domain conservative variables array conservative_variables using initial primitive variables entered by user.
    Enforces initial conditions.
    Some of the primitive variables can be dependent on coordinates.
    :return: None
    """
    global conservative_variables, is_multicomponent_flow
    start_time=time.time()
    if is_multicomponent_flow:
        conservative_variables=np.zeros((len(cells), 4 + num_of_components), dtype=np.float32)
        g_s=""
        for i in range(num_of_components):
            g_s+="np.float32("+str(g[i])+"),"
        g_s=g_s[:-1]
        mu_s=""
        for i in range(num_of_components):
            mu_s+="np.float32("+str(mu[i])+"),"
        mu_s=mu_s[:-1]
        ro0_s=""
        for i in range(num_of_components):
            ro0_s+="np.float32("+str(ro0[i])+"),"
        ro0_s=ro0_s[:-1]
        g_f=create_njit_function(g_s, "g_f")
        u_f=create_njit_function("np.float32("+str(u0)+")", "u_f")
        v_f=create_njit_function("np.float32("+str(v0)+")", "v_f")
        p_f=create_njit_function("np.float32("+str(p0)+")", "p_f")
        mus_f=create_njit_function(mu_s, "mus_f")
        ros_f=create_njit_function(ro0_s, "ros_f")
        @numba.njit(parallel=True)
        def domain_initialization_njit_loop(conservative_variables, cell_centres, num_of_components):
            for i in numba.prange(len(conservative_variables)):
                x=cell_centres[i][0]
                y=cell_centres[i][1]
                #mus_=np.zeros((num_of_components,),np.float32)
                mus_=mus_f(x,y)
                #ros_=np.zeros((num_of_components,),np.float32)
                ros_=ros_f(x,y)
                #gs_=np.zeros((num_of_components,),np.float32)
                gs_=g_f(x,y)
                u_=u_f(x,y)
                v_=v_f(x,y)
                p_=p_f(x,y)
                ro_=0 #np.sum(ros_)
                for j in range(num_of_components):
                    ro_+=ros_[j]
                g_=0
                for j in range(num_of_components):
                    g_+=ros_[j]/mus_[j]
                tmp=0
                for j in range(num_of_components):
                    tmp+=ros_[j]/mus_[j]/(gs_[j]-1)
                g_=g_/tmp+1
                E_=p_/(g_-1)/ro_+1/2*(u_**2+v_**2)
                conservative_variables[i][0]= ro_
                conservative_variables[i][1]= ro_ * u_
                conservative_variables[i][2]= ro_ * v_
                conservative_variables[i][3]= ro_ * E_
                for j in range(num_of_components):
                    conservative_variables[i][4 + j]=ros_[j]
        ts=time.time()
        domain_initialization_njit_loop(conservative_variables, cell_centres, num_of_components)
        print(ts-time.time())
    else:
        conservative_variables=np.zeros((len(cells), 4), dtype=np.float32)
        g_f=create_njit_function("np.float32("+str(g)+")", "g_f")
        u_f=create_njit_function("np.float32("+str(u0)+")", "u_f")
        v_f=create_njit_function("np.float32("+str(v0)+")", "v_f")
        p_f=create_njit_function("np.float32("+str(p0)+")", "p_f")
        ro_f=create_njit_function("np.float32("+str(ro0)+")", "ro_f")
        @numba.njit(parallel=True)
        def domain_initialization_njit_loop(conservative_variables, cell_centres):
            for i in numba.prange(len(conservative_variables)):
                x=cell_centres[i][0]
                y=cell_centres[i][1]
                g_=g_f(x,y)
                u_=u_f(x,y)/ref_c
                v_=v_f(x,y)/ref_c
                p_=p_f(x,y)/(ref_c**2*ref_ro)
                ro_=ro_f(x,y)/ref_ro
                if ro_>0:
                    E_=p_/(g_-1)/ro_+1/2*(u_**2+v_**2)
                else:
                    E_=0
                conservative_variables[i][0]= ro_
                conservative_variables[i][1]= ro_ * u_
                conservative_variables[i][2]= ro_ * v_
                conservative_variables[i][3]= ro_ * E_
        ts=time.time()
        domain_initialization_njit_loop(conservative_variables, cell_centres)
        print(ts-time.time())
    print(start_time - time.time())
    print("init  ", conservative_variables[0], conservative_variables[-1], num_of_components)


def domain_initialization_with_values(initial_conservative_variables):
    """
    Initializes domain conservative variables array conservative_variables using previous computation results.
    Enforces initial conditions.
    :param initial_conservative_variables: previous computation results, used as initial conditions
    :return: None
    """
    global conservative_variables
    conservative_variables=np.array(initial_conservative_variables, dtype=np.float32)
    #print("init  ", conservative_variables[0], num_of_components)


def cuda_arrays_initialization(num_of_components, is_viscous_flow):
    """
    Initializes all CUDA arrays needed for computation with arrays stored on host.
    :param num_of_components: Number of components in gas mixture
    :param is_viscous_flow: States if gas viscous or not
    :return: None
    """
    global NeighbourCells_cp, cell_centres_cp, Nodes_cp, Faces_cp, gradU, gradV, gradT, dts_cp, Res_cp, H_cp, J_Face_cp, \
        U_new, U_new_cp, face_from_cell_cp, cell_from_face_cp, L_cp, Normals_cp, Normals_sign_cp, BoundsMap_cp, \
        Bounds_cp, BFace_from_face_cp, S_cp, BoundFaces_cp, nface_of_cell_cp
    if is_mixed_mesh:
        nface_of_cell_cp = cp.asarray(nface_of_cell)
    U_new = np.zeros((len(cells), 4 + num_of_components), dtype=np.float32)
    U_new_cp = cp.asarray(U_new)
    face_from_cell_cp = cp.asarray(face_from_cell)
    cell_from_face_cp = cp.asarray(cell_from_face)
    L_cp = cp.asarray(face_lengths)
    Normals_cp = cp.asarray(normals)
    Normals_sign_cp = cp.asarray(normals_signs)
    BoundsMap_cp = cp.asarray(BoundsMap)
    Bounds_cp = cp.asarray(Mesh_boundary_conditions)
    BFace_from_face_cp = cp.asarray(boundary_face_from_face)
    BoundFaces_cp = cp.asarray(boundary_faces)
    S_cp = cp.asarray(cell_areas)
    J_Face_cp = cp.asarray(np.zeros((len(faces), 4 + num_of_components), dtype=np.float32))
    H_cp = cp.asarray(H)
    dts_cp = cp.asarray(np.zeros((len(cells)), np.float32))
    Res_cp = cp.asarray(np.zeros((4, len(cells)), np.float32))
    cell_centres_cp = cp.asarray(cell_centres, dtype=cp.float32)
    if is_viscous_flow:
        NeighbourCells_cp = cp.asarray(neighbour_cells, dtype=cp.int32)
        Nodes_cp = cp.asarray(nodes, dtype=cp.float32)
        Faces_cp = cp.asarray(faces, dtype=cp.int32)
        gradU = cp.asarray(np.zeros((len(cells), 2)), dtype=cp.float32)
        gradV = cp.asarray(np.zeros((len(cells), 2)), dtype=cp.float32)
        gradT = cp.asarray(np.zeros((len(cells), 2)), dtype=cp.float32)


def compute_g_cpu(ros, mu, gs, num_of_components):
    """
    Computes heat capacity ratio (g) for gas mixture with num_of_components components using CPU.
    :param ros: density array
    :param mu: molecular mass array
    :param gs: heat capacity ratio array
    :param num_of_components: number of components in gas mixture
    :return: resulting heat capacity ratio (g)
    """
    g_tmp = 0
    for k in range(num_of_components):
        g_tmp += ros[k] / mu[k]
    g = g_tmp
    g_tmp = 0
    for k in range(num_of_components):
        g_tmp += ros[k] / mu[k] / (gs[k] - 1)
    g = g / g_tmp + np.float32(1)
    return g


def compute_p_cpu(u0, u1, u2, u3, g):
    """
    Computes pressure using 4 conservative variables on CPU.
    :param u0: density (ro)
    :param u1: x-momentum density (ro*u)
    :param u2: y-momentum density (ro*v)
    :param u3: total energy density (ro*E)
    :param g: heat capacity ratio (g)
    :return: pressure (p)
    """
    return (g - np.float32(1)) * (u3 * u0 - np.float32(0.5) * (u1 ** np.float32(2) + u2 ** np.float32(2))) / u0


def adapt_mesh(TargetDeltaP, TargetDeltaUV, TargetDeltaRo, MinDelta, MaxDelta, ClearPoints, SDB, K, N, MC, HQ, nodes,
               faces, cells, boundary_faces_groups, neighbour_cells, cell_centres, cavity_points, conservative_variables, is_multicomponent_flow, mu, g, num_of_components):
    """
    Rebuilds mesh to satisfy conditions below.
    :param TargetDeltaP: max pressure difference between neighbour cells
    :param TargetDeltaUV: max velocity difference between neighbour cells
    :param TargetDeltaRo: max density difference between neighbour cells
    :param MinDelta: min distance between cell centers
    :param MaxDelta: max distance between cell centers
    :param ClearPoints: states if all existing points can be removed
    :param SDB:
    :param K:
    :param N:
    :param MC:
    :param HQ:
    :param nodes: mesh nodes array
    :param faces: mesh faces array
    :param cells: mesh cells array
    :param boundary_faces_groups: arrays of boundary faces
    :param neighbour_cells: cell-connectivity array
    :param cell_centres: cell centers array
    :param cavity_points: point array which indicates solid body or domain boundaries
    :param conservative_variables: conservative variables array on host
    :param is_multicomponent_flow: states if gas mixture is multi-component
    :param mu: molar mass (array)
    :param g: heat capacity ratio (array)
    :param num_of_components: number of components in gas mixture
    :return: rebuilt mesh dictionary
    """
    RoGrid = []
    for i in range(len(conservative_variables)):
        c = conservative_variables[i]
        nb_ = neighbour_cells[i]
        nb_ind = []
        nb = []
        for j in range(len(nb_)):
            if nb_[j] >= 0:
                nb_ind.append(nb_[j])
                nb.append(conservative_variables[nb_[j]])
        Ls = [
            ((cell_centres[i][0] - cell_centres[ind][0]) ** 2 + (cell_centres[i][1] - cell_centres[ind][1]) ** 2) ** (1 / 2)
            for ind in nb_ind]
        dRo = max([abs(c[0] - nb[j][0]) / Ls[j] for j in range(len(nb))])
        dUV = max(max([abs(c[1] / c[0] - nb[j][1] / nb[j][0]) / Ls[j] for j in range(len(nb))]),
                  max([abs(c[2] / c[0] - nb[j][2] / nb[j][0]) / Ls[j] for j in range(len(nb))]))
        Ps = []
        g_=g
        if is_multicomponent_flow:
            g_ = compute_g_cpu(c[4:], mu, g, num_of_components)
        p = compute_p_cpu(c[0], c[1], c[2], c[3], g_)
        Ps.append(p)
        for nbj in nb:
            if is_multicomponent_flow:
                g_ = compute_g_cpu(nbj[4:], mu, g, num_of_components)
            p = compute_p_cpu(nbj[0], nbj[1], nbj[2], nbj[3], g_)
            Ps.append(p)
        dP = max([abs(Ps[0] - Ps[j]) / Ls[j - 1] for j in range(1, len(Ps))])
        mx = min([TargetDeltaRo / dRo, TargetDeltaUV / dUV, TargetDeltaP / dP])
        mx = max(mx, MinDelta)
        mx = min(MaxDelta, mx)
        RoGrid.append(mx)

    RoGrid = np.array(RoGrid)
    BoundFacesGroups1 = [faces[bf] for bf in boundary_faces_groups]
    if ClearPoints:
        V = []
        V_ind = []
        for j in range(len(BoundFacesGroups1)):
            for f in BoundFacesGroups1[j]:
                for i in [0, 1]:
                    if not (f[i] in V_ind):
                        V_ind.append(f[i])
                        V.append(nodes[f[i]])
        for k in range(len(BoundFacesGroups1)):
            for j in range(len(BoundFacesGroups1[k])):
                for i in [0, 1]:
                    BoundFacesGroups1[k][j][i] = V_ind.index(BoundFacesGroups1[k][j][i])
        V = np.array(V, np.float64)
    else:
        V = np.array(nodes, np.float64)
    if SDB:
        V, BoundFacesGroups1 = SubDivBounds(V, cell_centres, RoGrid, BoundFacesGroups1)
    print(len(V))
    PlotPointCloud(V, Dims=[0, 0, 0, 0])
    # points,new_points=generate_poisson_disk_samplesNP_inGrid(nodes,cells,neighbour_cells,cell_centres,RoGrid,V, prec=0.000001, k=40)
    points, new_points = generate_poisson_disk_samplesNP_inGrid_splited(nodes, cells, neighbour_cells, cell_centres,
                                                                        RoGrid, V, 0.000001, K, N, MC, HQ)
    print(len(points))
    PlotPointCloud(points, Dims=[0, 0, 0, 0])

    prec = 0.000000000001

    print("------")
    V = points.copy()

    PlotConstraints(V, BoundFacesGroups1, Dims=[0, 0, 0, 0])
    PlotPointCloud(V, Dims=[0, 0, 0, 0])

    print("----")
    start_time = time.time()
    RD = Triang(V, BoundFacesGroups1, cavity_points, prec)
    print(f"Rate: {(time.time() - start_time) / len(V) * 1000} s/(1k points)")
    prec = 0.00000000001
    start_time = time.time()
    NonD = CheckGridDel(RD["nodes"], RD["cells"], RD["neighbour_cells"], False, prec)
    print(time.time() - start_time)
    print("Non-D: ", NonD)
    print(len(RD["nodes"]), len(RD["faces"]), len(RD["cells"]))
    return RD


@numba.njit(parallel=True)
def grid_to_grid_interpolation(cell_centres, conservative_variables, cell_centres_new):
    """
    Roughly interpolates conservative variables from one mesh to another.
    :param cell_centres: cell centres array of old grid
    :param conservative_variables: conservative variables array of old grid
    :param cell_centres_new: cell centres array of new grid
    :return: conservative variables array of new grid
    """
    conservative_variables_new=np.zeros((len(cell_centres_new), len(conservative_variables[0])), np.float32)
    for i in numba.prange(len(cell_centres_new)):
        j=np.argmin((cell_centres[::, 0] - cell_centres_new[i][0]) ** 2 + (cell_centres[::, 1] - cell_centres_new[i][1]) ** 2)
        conservative_variables_new[i]=conservative_variables[j].copy()
    return conservative_variables_new


def import_from_computegui():
    """
    Imports variables from ComputeGUI to Compute global context.
    :return: None
    """
    global cells, cell_centres, boundary_faces, num_of_components, boundary_faces_groups, is_mixed_mesh, face_from_cell, \
        cell_from_face, face_lengths, normals, normals_signs, boundary_face_from_face, cell_areas, faces, H, neighbour_cells, nodes, nface_of_cell
    num_of_components = int(ComputeGUI.saveable_parameters_dict["num_of_components"])
    cells = ComputeGUI.session_parameters_dict["mesh"]["cells"]
    cell_centres = ComputeGUI.session_parameters_dict["mesh"]["cell_centres"]
    boundary_faces = ComputeGUI.session_parameters_dict["mesh"]["boundary_faces"]
    boundary_faces_groups = ComputeGUI.session_parameters_dict["mesh"]["boundary_faces_groups"]
    is_mixed_mesh = ComputeGUI.session_parameters_dict["mesh"]["is_mixed_mesh"]
    face_from_cell = ComputeGUI.session_parameters_dict["mesh"]["face_from_cell"]
    cell_from_face = ComputeGUI.session_parameters_dict["mesh"]["cell_from_face"]
    face_lengths = ComputeGUI.session_parameters_dict["mesh"]["face_lengths"]
    normals = ComputeGUI.session_parameters_dict["mesh"]["normals"]
    normals_signs = ComputeGUI.session_parameters_dict["mesh"]["normals_signs"]
    boundary_face_from_face = ComputeGUI.session_parameters_dict["mesh"]["boundary_face_from_face"]
    cell_areas = ComputeGUI.session_parameters_dict["mesh"]["cell_areas"]
    faces = ComputeGUI.session_parameters_dict["mesh"]["faces"]
    H = ComputeGUI.session_parameters_dict["mesh"]["cell_height"]
    neighbour_cells = ComputeGUI.session_parameters_dict["mesh"]["neighbour_cells"]
    nodes = ComputeGUI.session_parameters_dict["mesh"]["nodes"]
    if is_mixed_mesh:
        nface_of_cell = ComputeGUI.session_parameters_dict["mesh"]["nface_of_cell"]

def safe_start():
    try:
        start()
    except Exception as e:
        print("Exception occurred in computation thread:",e)
        ComputeGUI.session_parameters_dict["stop_computation"] = True
        ComputeGUI.session_parameters_dict["computation_stopped"] = True
        ComputeGUI.session_parameters_dict["pause_computation"] = False
def start():
    """
    Prepares and starts computation process.
    :return: None
    """
    import_from_computegui()

    global num_of_components, Stp, DM, ct, stopCond, CFL, PseudoTime, Min_dt, Max_dt, Disp, TUpdate, image_capture, g, ro0, u0, \
        v0, p0, is_multicomponent_flow, mu, Uinit, Mesh_boundary_conditions, BoundsMap, U_host, \
        Uv, GridDim, colors, conservative_variables, Ui, U_cp, U_new_cp, labels, Uc, Uc_device, colors_device, Uminmax_device, Uminmax, \
        Uvar, window_closed, Time, tmpT, dt, dt_real, FirstStart
    cuda_line_integrals = []

    ComputeGUI.session_parameters_dict["visual_await_compute"]=True
    is_multicomponent_flow = ComputeGUI.saveable_parameters_dict["multicomponent_flow"]
    SolvType = ComputeGUI.saveable_parameters_dict["conv_solver"]
    EntrFix, vl, vnl = ComputeGUI.saveable_parameters_dict["entropy_fix"], float(ComputeGUI.saveable_parameters_dict["turkel_vl"]), float(ComputeGUI.saveable_parameters_dict["turkel_vnl"])
    GodunovPTOL = float(ComputeGUI.saveable_parameters_dict["godunov_p_tol"])
    GodunovPIter = int(ComputeGUI.saveable_parameters_dict["godunov_p_iter"])
    VacuumResolver = ComputeGUI.saveable_parameters_dict["vacuum_resolver"]
    is_viscous_flow = ComputeGUI.saveable_parameters_dict["viscid_flow"]
    ct = ComputeGUI.saveable_parameters_dict["stop_condition"]

    stopCond = np.float32(ComputeGUI.saveable_parameters_dict["stop_condition_value"])
    cond = 0
    if ct == "Residual":
        cond = -10e30
        stopCond = -stopCond
    CFL = np.float32(ComputeGUI.saveable_parameters_dict["cfl"])
    PseudoTime = ComputeGUI.saveable_parameters_dict["pseudo_time"]
    if ComputeGUI.saveable_parameters_dict["comp_mode"] == "Batch":
        BatchMode = True
        TurboN = int(ComputeGUI.saveable_parameters_dict["batch_size"])
        TurboN = TurboN if TurboN > 2 else 2
    else:
        BatchMode = False
    Min_dt = np.float32(ComputeGUI.saveable_parameters_dict["min_dt"])
    Max_dt = np.float32(ComputeGUI.saveable_parameters_dict["max_dt"])
    Disp = ComputeGUI.saveable_parameters_dict["display"]
    TUpdate = np.float32(ComputeGUI.saveable_parameters_dict["display_update_time"])

    if not ComputeGUI.saveable_parameters_dict["load_init_values"]:
        u0 = ComputeGUI.saveable_parameters_dict["u0"]
        v0 = ComputeGUI.saveable_parameters_dict["v0"]
        p0 = ComputeGUI.saveable_parameters_dict["p0"]

    if is_multicomponent_flow:
        g = np.array(ComputeGUI.saveable_parameters_dict["g"], np.float32)
        if not ComputeGUI.saveable_parameters_dict["load_init_values"]:
            ro0 = np.array(ComputeGUI.saveable_parameters_dict["ro0"])
        mu = np.array(ComputeGUI.saveable_parameters_dict["mu"], np.float32)
    else:
        num_of_components = 0
        DM = ComputeGUI.saveable_parameters_dict["dim_values"]
        g = np.float32(ComputeGUI.saveable_parameters_dict["g"][0])
        if not ComputeGUI.saveable_parameters_dict["load_init_values"]:
            ro0 = ComputeGUI.saveable_parameters_dict["ro0"][0]
        mu = np.float32(ComputeGUI.saveable_parameters_dict["mu"][0])
        global ref_ro, ref_p, ref_T, ref_c
        if DM:
            R = 8.3144626 / mu
            ref_ro = np.float32(ComputeGUI.saveable_parameters_dict["ref_ro"])
            ref_p = np.float32(ComputeGUI.saveable_parameters_dict["ref_p"])
            ref_T = np.float32(ref_p / (R * ref_ro))
            ref_c = np.float32((g * R * ref_T) ** (1 / 2))
        else:
            ref_c = np.float32(1)
            ref_ro = np.float32(1)
            ref_T = np.float32(1)
            ref_p = np.float32(1)

    if not ComputeGUI.saveable_parameters_dict["load_init_values"]:
        domain_initialization()
    else:
        if ComputeGUI.saveable_parameters_dict["use_previous_result"]:
            initial_values=ComputeGUI.session_parameters_dict["computation_result"]
        elif ComputeGUI.saveable_parameters_dict["value_interpolation"]:
            initial_values=grid_to_grid_interpolation(ComputeGUI.session_parameters_dict["initial_values_cell_centres"],
                                                                                       ComputeGUI.session_parameters_dict["initial_values"], cell_centres)
        else:
            initial_values=ComputeGUI.session_parameters_dict["initial_values"]
        domain_initialization_with_values(initial_values)

    #Mesh_boundary_conditions = create_boundary_conditions(ComputeGUI.saveable_parameters_dict["boundary_types_table"], 0)
    BoundsMap = np.zeros((len(boundary_faces)), dtype=np.int32)
    print(len(boundary_faces_groups),ComputeGUI.saveable_parameters_dict["boundaries_table"])
    for i in range(len(boundary_faces)):
        f = boundary_faces[i]
        for j in range(len(boundary_faces_groups)):
            if f in boundary_faces_groups[j]:
                BoundsMap[i] = ComputeGUI.saveable_parameters_dict["boundaries_table"][j]
                break
    cuda_arrays_initialization(num_of_components, is_viscous_flow)
    U_cp = cp.asarray(conservative_variables)
    threadsperblock = (512,)
    blockspergrid = (int(np.ceil(J_Face_cp.shape[0] / threadsperblock[0])),)
    blockspergrid1 = (int(np.ceil(U_cp.shape[0] / threadsperblock[0])),)

    stream = cp.cuda.Stream()
    calculate_expressions=bool(ComputeGUI.saveable_parameters_dict["calculate_expressions"])
    if not (is_multicomponent_flow):
        if calculate_expressions:
            line_integral_results_dict={}
            for i in range(len(ComputeGUI.saveable_parameters_dict["expression_table"])):
                if int(ComputeGUI.saveable_parameters_dict["expression_table"][i][2]) < len(ComputeGUI.saveable_parameters_dict["boundary_names"]):
                    line_integral_results_dict[ComputeGUI.saveable_parameters_dict["expression_table"][i][0]]=0
                    ind = int(ComputeGUI.saveable_parameters_dict["expression_table"][i][2])
                    cuda_line_integrals.append([ind, ComputeGUI.saveable_parameters_dict["expression_table"][i][4], ComputeGUI.saveable_parameters_dict["expression_table"][i][0]])
            num_cuda_expr = len(cuda_line_integrals)
            if len(cuda_line_integrals) > 0:
                if is_viscous_flow:
                    l_heat = str(ComputeGUI.saveable_parameters_dict["therm_cond"])
                    mu_visc = str(ComputeGUI.saveable_parameters_dict["dyn_visc"])
                    mu_visc_bulk = str(ComputeGUI.saveable_parameters_dict["dyn_visc_bulk"])
                    modified_visc_stress_tensor = bool(ComputeGUI.saveable_parameters_dict["modified_visc_stress_tensor"])
                else:
                    l_heat = ""
                    mu_visc = ""
                    mu_visc_bulk = ""
                    modified_visc_stress_tensor=False
                ExprCUDA = create_cuda_expression_kernel(cuda_line_integrals, boundary_faces_groups, is_viscous_flow, modified_visc_stress_tensor, mu_visc, mu_visc_bulk, l_heat)
                BoundFacesGroups_flat = []
                for i in range(len(boundary_faces_groups)):
                    for j in range(len(boundary_faces_groups[i])):
                        BoundFacesGroups_flat.append(boundary_faces_groups[i][j])
                BoundFacesGroups_cp = cp.asarray(BoundFacesGroups_flat, dtype=cp.int32)
                ExprRes = cp.asarray(np.zeros((num_cuda_expr,), np.float32))
        else:
            num_cuda_expr = 0
    else:
        num_cuda_expr = 0

    ComputeGUI.session_parameters_dict["visual_data_update_ready"] = False
    Time = 0
    tmpT = 0
    dt = 0
    dt_real = 0
    j = 0


    nc = len(U_cp)
    nf = len(J_Face_cp)

    RK_method=ComputeGUI.saveable_parameters_dict["rk_method"]
    As_dict = {"JST-2": [1 , 1],"JST-3": [1 , 1 , 1],"JST-4": [1 , 1 , 1, 1],"JST-5": [1 , 1 , 1 , 1 , 1],
               "SSP-RK(1,1)": [0],"SSP-RK(2,2)": [0, 1/2], "SSP-RK(3,3)": [0, 3/4, 1/3]}
    Bs_dict = {"JST-2": [0 , 0],"JST-3": [0 , 0 , 0],"JST-4": [0 , 0 , 0, 0],"JST-5": [0, 0, 0, 0, 0],
               "SSP-RK(1,1)": [1],"SSP-RK(2,2)": [1, 1/2], "SSP-RK(3,3)": [1, 1/4, 2/3]}
    Cs_dict = {"JST-2": [1/2 , 1],"JST-3": [1/4 , 1/3 , 1],"JST-4": [1/4 , 1/3 , 1/2, 1],"JST-5": [1/4, 1/6, 3/8, 1/2, 1],
               "SSP-RK(1,1)": [1],"SSP-RK(2,2)": [1, 1/2], "SSP-RK(3,3)": [1, 1/4, 2/3]}
    As = np.array(As_dict[RK_method], np.float32)
    Bs = np.array(Bs_dict[RK_method], np.float32)
    Cs = np.array(Cs_dict[RK_method], np.float32)


    dt_gpu = cp.array(0, dtype=cp.float32)
    dt_real_gpu = cp.array(0, dtype=cp.float32)
    Total_time_gpu = cp.array(0, dtype=cp.float32)
    Min_dt_host = Min_dt
    Max_dt_host = Max_dt
    Min_dt = cp.array(Min_dt, dtype=cp.float32)
    Max_dt = cp.array(Max_dt, dtype=cp.float32)
    NC = cp.array(nc, dtype=cp.int32)
    NF = cp.array(nf, dtype=cp.int32)
    CFL_host = CFL
    CFL = cp.array(CFL, dtype=cp.float32)
    res_gpu = cp.array([0] * 4, dtype=cp.float32)
    PseudoTime_host = 1 if PseudoTime else 0
    PseudoTime_gpu = cp.array(PseudoTime_host, dtype=cp.int32)
    Mesh_boundary_conditions = create_boundary_conditions(ComputeGUI.saveable_parameters_dict["boundary_types_table"], Time)
    Bounds_cp = cp.asarray(Mesh_boundary_conditions)
    U_new_cp = U_cp.copy()
    g_gpu = cp.array(g, dtype=cp.float32)


    block_minmax = 256
    sm = cp.cuda.runtime.getDeviceProperties(0)['multiProcessorCount']
    grid_minmax = min((nc + block_minmax - 1) // block_minmax, 8 * sm)
    minmax_placeholder = cp.array(0, dtype=cp.float32)
    result_max_ord = cp.array(0, dtype=cp.uint32)
    result_min_ord = cp.array(0, dtype=cp.uint32)

    if is_multicomponent_flow:
        Module_CUDAC_MD = generate_nd_compute_kernels(num_of_components)
        moduleMD = cp.RawModule(code=Module_CUDAC_MD)
        ComputeRes_MD = moduleMD.get_function('ComputeRes_MD')
        UpdateU_MD = moduleMD.get_function('UpdateU_MD')
        LoopFaces_MD = moduleMD.get_function('LoopFaces_MD')
        AdjustDT_MD = moduleMD.get_function('AdjustDT_MD')
        ComputeTimeStep_MD = moduleMD.get_function('ComputeTimeStep_MD')

        ComputeLiqVar_MD = moduleMD.get_function('ComputeLiqVar_MD')
        #AdjustUminmax = moduleMD.get_function('AdjustUminmax')
        #ComputeColors = moduleMD.get_function('ComputeColors')

        mu_gpu = cp.array(mu, dtype=cp.float32)
        if not(BatchMode):
            with stream:
                stream.begin_capture()
                ComputeTimeStep_MD(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL, g_gpu, mu_gpu, NC, num_of_components))
                minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                minmax_kernel((grid_minmax,), (block_minmax,), (dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                AdjustDT_MD((1,), (1,), (dt_gpu, Min_dt, Max_dt, dt_real_gpu, Total_time_gpu))
                LoopFaces_MD(blockspergrid, threadsperblock, (
                    J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp, Normals_cp,
                    cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                UpdateU_MD(blockspergrid1, threadsperblock, (
                    U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[0], Bs[0], Cs[0], face_from_cell_cp, Normals_sign_cp, L_cp,
                    S_cp, nc, num_of_components))
                for i in range(1, len(As)):
                    LoopFaces_MD(blockspergrid, threadsperblock, (
                        J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                    UpdateU_MD(blockspergrid1, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[i], Bs[i], Cs[i], face_from_cell_cp, Normals_sign_cp,
                        L_cp, S_cp, nc, num_of_components))
                ComputeRes_MD(blockspergrid1, threadsperblock,
                              (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_gpu, NC, num_of_components))
                for i in range(4):
                    minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                    minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                    unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                graphEvenIter = stream.end_capture()
            stream.synchronize()
            with stream:
                stream.begin_capture()
                ComputeTimeStep_MD(blockspergrid1, threadsperblock,
                                   (U_new_cp, H_cp, dts_cp, CFL, g_gpu, mu_gpu, NC, num_of_components))
                minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                minmax_kernel((grid_minmax,), (block_minmax,), (dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                AdjustDT_MD((1,), (1,), (dt_gpu, Min_dt, Max_dt, dt_real_gpu, Total_time_gpu))
                LoopFaces_MD(blockspergrid, threadsperblock, (
                    J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                    Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                UpdateU_MD(blockspergrid1, threadsperblock, (
                    U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[0], Bs[0], Cs[0], face_from_cell_cp, Normals_sign_cp, L_cp,
                    S_cp, nc, num_of_components))
                for i in range(1, len(As)):
                    LoopFaces_MD(blockspergrid, threadsperblock, (
                        J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                    UpdateU_MD(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[i], Bs[i], Cs[i], face_from_cell_cp, Normals_sign_cp,
                        L_cp, S_cp, nc, num_of_components))
                ComputeRes_MD(blockspergrid1, threadsperblock,
                              (Res_cp, U_new_cp, U_cp, dts_cp, dt_gpu, PseudoTime_gpu, NC, num_of_components))
                for i in range(4):
                    minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                    minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                    unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                graphOddIter = stream.end_capture()
            stream.synchronize()
        else:
            CreateBoundsCUDA = create_nd_bounds_generator(ComputeGUI.saveable_parameters_dict["boundary_types_table"], g, mu)
            nb = len(ComputeGUI.saveable_parameters_dict["boundary_types_table"])
            with stream:
                stream.begin_capture()
                for Iters in range(int(TurboN / 2)):
                    CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                    ComputeTimeStep_MD(blockspergrid1, threadsperblock,
                                       (U_cp, H_cp, dts_cp, CFL, g_gpu, mu_gpu, NC, num_of_components))
                    minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                    minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                    unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                    AdjustDT_MD((1,), (1,), (dt_gpu, Min_dt, Max_dt, dt_real_gpu, Total_time_gpu))
                    LoopFaces_MD(blockspergrid1, threadsperblock, (
                        J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                    UpdateU_MD(blockspergrid, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, num_of_components))
                    for i in range(1, len(As)):
                        LoopFaces_MD(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                        UpdateU_MD(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, num_of_components))

                    CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                    ComputeTimeStep_MD(blockspergrid1, threadsperblock,
                                       (U_new_cp, H_cp, dts_cp, CFL, g_gpu, mu_gpu, NC, num_of_components))
                    minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                    minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                    unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                    AdjustDT_MD((1,), (1,), (dt_gpu, Min_dt, Max_dt, dt_real_gpu, Total_time_gpu))
                    LoopFaces_MD(blockspergrid, threadsperblock, (
                        J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                    UpdateU_MD(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, num_of_components))
                    for i in range(1, len(As)):
                        LoopFaces_MD(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g_gpu, mu_gpu, nf, num_of_components))
                        UpdateU_MD(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_gpu, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, num_of_components))
                ComputeRes_MD(blockspergrid1, threadsperblock,
                              (Res_cp, U_new_cp, U_cp, dts_cp, dt_gpu, PseudoTime_gpu, NC, num_of_components))
                for i in range(4):
                    minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                    minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                    unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                graphT = stream.end_capture()
            stream.synchronize()
    else:
        l_heat = str(ComputeGUI.saveable_parameters_dict["therm_cond"])
        mu_visc = str(ComputeGUI.saveable_parameters_dict["dyn_visc"])
        mu_visc_bulk = str(ComputeGUI.saveable_parameters_dict["dyn_visc_bulk"])
        modified_visc_stress_tensor = bool(ComputeGUI.saveable_parameters_dict["modified_visc_stress_tensor"])
        LM=bool(ComputeGUI.saveable_parameters_dict["low_mach"])
        LM_M0=str(ComputeGUI.saveable_parameters_dict["low_mach_m0"])
        module = cp.RawModule(code=generate_1d_compute_kernels(is_mixed_mesh, is_viscous_flow, modified_visc_stress_tensor, mu_visc + "/" + str(ref_ro * ref_c),
                                                               mu_visc_bulk + "/" + str(ref_ro * ref_c),
                                                               l_heat + "/" + str(ref_ro * ref_c ** 3 / ref_T), ref_T, ref_ro,
                                                               EntrFix, SolvType, vl, vnl, GodunovPIter, GodunovPTOL,
                                                               VacuumResolver, LM, LM_M0))
        LoopFaces = module.get_function('LoopFaces')
        UpdateU = module.get_function('UpdateU')
        ComputeRes = module.get_function('ComputeRes')
        ComputeTimeStep = module.get_function('ComputeTimeStep')
        AdjustDT = module.get_function('AdjustDT')


        ComputeLiqVar = module.get_function('ComputeLiqVar')
        #ComputeColors = module.get_function('ComputeColors')
        #AdjustUminmax = module.get_function('AdjustUminmax')
        if is_viscous_flow:
            ComputeGrad = module.get_function('ComputeGrad')


            ref_c_gpu = cp.array(ref_c, dtype=cp.float32)
            if not is_mixed_mesh:
                if not (BatchMode):
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        ComputeGrad(blockspergrid1, threadsperblock, (
                        gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                        Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                        LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                            L_cp))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc))
                        for i in range(1, len(As)):
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphEvenIter = stream.end_capture()
                    stream.synchronize()
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        ComputeGrad(blockspergrid1, threadsperblock, (
                        gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                        Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                        LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                            L_cp))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc))
                        for i in range(1, len(As)):
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                            Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                                Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                                L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphOddIter = stream.end_capture()
                else:
                    CreateBoundsCUDA = create_1d_bounds_generator(ComputeGUI.saveable_parameters_dict["boundary_types_table"], g, ref_ro, ref_c)
                    nb = len(ComputeGUI.saveable_parameters_dict["boundary_types_table"])
                    with stream:
                        stream.begin_capture()
                        for Iters in range(int(TurboN / 2)):
                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                            for i in range(1, len(As)):
                                ComputeGrad(blockspergrid1, threadsperblock, (
                                gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                                NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                                LoopFaces(blockspergrid, threadsperblock, (
                                    J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                    BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV,
                                    gradT, Nodes_cp, Faces_cp, L_cp))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc))

                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                            for i in range(1, len(As)):
                                ComputeGrad(blockspergrid1, threadsperblock, (
                                gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                                NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc))
                                LoopFaces(blockspergrid, threadsperblock, (
                                    J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                    BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV,
                                    gradT, Nodes_cp, Faces_cp, L_cp))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphT = stream.end_capture()
                    stream.synchronize()
            else:
                print("mu_visc", mu_visc)
                if not(BatchMode):
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        ComputeGrad(blockspergrid1, threadsperblock, (
                        gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                        Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc, nface_of_cell_cp))
                        LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                            L_cp))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        for i in range(1, len(As)):
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc,
                            nface_of_cell_cp))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphEvenIter = stream.end_capture()
                    stream.synchronize()
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        ComputeGrad(blockspergrid1, threadsperblock, (
                        gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                        Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc, nface_of_cell_cp))
                        LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                            L_cp))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        for i in range(1, len(As)):
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp, NeighbourCells_cp,
                            Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc, nface_of_cell_cp))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                                Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT, Nodes_cp, Faces_cp,
                                L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphOddIter = stream.end_capture()
                else:
                    CreateBoundsCUDA = create_1d_bounds_generator(ComputeGUI.saveable_parameters_dict["boundary_types_table"], g, ref_ro, ref_c)
                    nb = len(ComputeGUI.saveable_parameters_dict["boundary_types_table"])
                    with stream:
                        stream.begin_capture()
                        for Iters in range(int(TurboN / 2)):
                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc,
                            nface_of_cell_cp))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                            for i in range(1, len(As)):
                                ComputeGrad(blockspergrid1, threadsperblock, (
                                gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                                NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc,
                                nface_of_cell_cp))
                                LoopFaces(blockspergrid, threadsperblock, (
                                    J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                    BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV,
                                    gradT, Nodes_cp, Faces_cp, L_cp))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))

                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            ComputeGrad(blockspergrid1, threadsperblock, (
                            gradU, gradV, gradT, U_new_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                            NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc,
                            nface_of_cell_cp))
                            LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV, gradT,
                                Nodes_cp, Faces_cp, L_cp))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                            for i in range(1, len(As)):
                                ComputeGrad(blockspergrid1, threadsperblock, (
                                gradU, gradV, gradT, U_cp, face_from_cell_cp, Normals_sign_cp, L_cp, S_cp,
                                NeighbourCells_cp, Normals_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, g, nc,
                                nface_of_cell_cp))
                                LoopFaces(blockspergrid, threadsperblock, (
                                    J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                    BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf, cell_centres_cp, gradU, gradV,
                                    gradT, Nodes_cp, Faces_cp, L_cp))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphT = stream.end_capture()
                    stream.synchronize()
        else:
            ref_c_gpu = cp.array(ref_c, dtype=cp.float32)
            if is_mixed_mesh:
                if not (BatchMode):
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        LoopFaces(blockspergrid, threadsperblock, (
                        J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g, nf))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        for i in range(1, len(As)):
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphEvenIter = stream.end_capture()
                    stream.synchronize()
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        LoopFaces(blockspergrid, threadsperblock, (
                        J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g, nf))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        for i in range(1, len(As)):
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphOddIter = stream.end_capture()
                else:
                    CreateBoundsCUDA = create_1d_bounds_generator(ComputeGUI.saveable_parameters_dict["boundary_types_table"], g, ref_ro, ref_c)
                    nb = len(ComputeGUI.saveable_parameters_dict["boundary_types_table"])
                    with stream:
                        stream.begin_capture()
                        for Iters in range(int(TurboN / 2)):
                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                            for i in range(1, len(As)):
                                LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))

                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                            for i in range(1, len(As)):
                                LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc, nface_of_cell_cp))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphT = stream.end_capture()
                    stream.synchronize()
            else:
                if not(BatchMode):
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        LoopFaces(blockspergrid, threadsperblock, (
                        J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g, nf))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc))
                        for i in range(1, len(As)):
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphEvenIter = stream.end_capture()
                    stream.synchronize()
                    with stream:
                        stream.begin_capture()
                        ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                        minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                        unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                        AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                        LoopFaces(blockspergrid, threadsperblock, (
                        J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                        Normals_cp, cell_from_face_cp, g, nf))
                        UpdateU(blockspergrid1, threadsperblock, (
                        U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                        Normals_sign_cp, L_cp, S_cp, nc))
                        for i in range(1, len(As)):
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp, BoundFaces_cp,
                            Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphOddIter = stream.end_capture()
                else:
                    CreateBoundsCUDA = create_1d_bounds_generator(ComputeGUI.saveable_parameters_dict["boundary_types_table"], g, ref_ro, ref_c)
                    nb = len(ComputeGUI.saveable_parameters_dict["boundary_types_table"])
                    with stream:
                        stream.begin_capture()
                        for Iters in range(int(TurboN / 2)):
                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                            for i in range(1, len(As)):
                                LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_new_cp, U_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc))

                            CreateBoundsCUDA((1,), (nb,), (Total_time_gpu, Bounds_cp))
                            ComputeTimeStep(blockspergrid1, threadsperblock, (U_new_cp, H_cp, dts_cp, CFL_host, g, nc))
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            minmax_kernel((grid_minmax,), (block_minmax,),(dts_cp, np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, dt_gpu, minmax_placeholder))
                            AdjustDT((1,), (1,), (dt_gpu, Min_dt_host, Max_dt_host, ref_c, dt_real_gpu, Total_time_gpu))
                            LoopFaces(blockspergrid, threadsperblock, (
                            J_Face_cp, U_new_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                            BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                            UpdateU(blockspergrid1, threadsperblock, (
                            U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[0], Bs[0], Cs[0], face_from_cell_cp,
                            Normals_sign_cp, L_cp, S_cp, nc))
                            for i in range(1, len(As)):
                                LoopFaces(blockspergrid, threadsperblock, (
                                J_Face_cp, U_cp, face_from_cell_cp, BoundsMap_cp, Bounds_cp, BFace_from_face_cp,
                                BoundFaces_cp, Normals_cp, cell_from_face_cp, g, nf))
                                UpdateU(blockspergrid1, threadsperblock, (
                                U_cp, U_new_cp, J_Face_cp, dts_cp, dt_gpu, PseudoTime_host, As[i], Bs[i], Cs[i], face_from_cell_cp,
                                Normals_sign_cp, L_cp, S_cp, nc))
                        ComputeRes(blockspergrid1, threadsperblock,
                                   (Res_cp, U_cp, U_new_cp, dts_cp, dt_gpu, PseudoTime_host, nc))
                        for i in range(4):
                            minmax_init((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                            minmax_kernel((grid_minmax,), (block_minmax,),(Res_cp[i], np.uint32(nc), result_min_ord, result_max_ord))
                            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, minmax_placeholder, res_gpu[i]))
                        graphT = stream.end_capture()
                    stream.synchronize()
    if Disp:
        if is_multicomponent_flow:
            labels = ["ro", "u", "v", "T", "P", "Vabs", "M"]
            labels.extend([f"ro{i}/ro" for i in range(num_of_components)])
        else:
            if is_viscous_flow:
                labels = ["ro", "u", "v", "T", "P", "Vabs", "M", "ro r.", "rou r.", "rov r.", "roE r.", "ds",
                          "abs(grad u)",
                          "abs(grad v)", "abs(grad T)", "Q-cr", "wz"]
            else:
                labels = ["ro", "u", "v", "T", "P", "Vabs", "M", "ro r.", "rou r.", "rov r.", "roE r.", "ds"]
        Uv = cp.asarray(nodes)
        Ui = cp.asarray(cells)
        tmp1 = np.max(nodes, axis=0)
        tmp2 = np.min(nodes, axis=0)
        GridDim = [[tmp2[0], tmp1[0]], [tmp2[1], tmp1[1]]]
        nl = len(labels)
        Uc = cp.asarray(np.zeros((nl, nc), dtype=np.float32))

        NL = cp.asarray(nl, dtype=cp.int32)
        if is_multicomponent_flow:
            with stream:
                stream.begin_capture()
                ComputeLiqVar_MD((int(nc / int(1024 / nl) + 1), 1), (int(1024 / nl), nl),
                                 (U_cp, Uc, g_gpu, mu_gpu, num_of_components, NC, NL))
                graphOddColor = stream.end_capture()
            stream.synchronize()
            with stream:
                stream.begin_capture()
                ComputeLiqVar_MD((int(nc / int(1024 / nl) + 1), 1), (int(1024 / nl), nl),
                                 (U_new_cp, Uc, g_gpu, mu_gpu, num_of_components, NC, NL))
                graphEvenColor = stream.end_capture()
            stream.synchronize()
        else:
            if is_viscous_flow:
                with stream:
                    stream.begin_capture()
                    ComputeLiqVar((int(nc * nl / 1024) + 1,), (int(1024),),
                                  (U_cp, Uc, g, ref_ro, ref_c, ref_T, nc, nl, Res_cp, gradU, gradV, gradT))
                    graphOddColor = stream.end_capture()
                stream.synchronize()
                with stream:
                    stream.begin_capture()
                    ComputeLiqVar((int(nc * nl / 1024) + 1,), (int(1024),),
                                  (U_new_cp, Uc, g, ref_ro, ref_c, ref_T, nc, nl, Res_cp, gradU, gradV, gradT))
                    graphEvenColor = stream.end_capture()
                stream.synchronize()
            else:
                with stream:
                    stream.begin_capture()
                    ComputeLiqVar((int(nc * nl / 1024) + 1,), (int(1024),),
                                  (U_cp, Uc, g, ref_ro, ref_c, ref_T, nc, nl, Res_cp))
                    graphOddColor = stream.end_capture()
                stream.synchronize()
                with stream:
                    stream.begin_capture()
                    ComputeLiqVar((int(nc * nl / 1024) + 1,), (int(1024),),
                                  (U_new_cp, Uc, g, ref_ro, ref_c, ref_T, nc, nl, Res_cp))
                    graphEvenColor = stream.end_capture()
                stream.synchronize()

        graphOddColor.launch(stream=stream)
        stream.synchronize()

    if Disp:
        ComputeGUI.session_parameters_dict["buffers_ready_to_load"]=True
        while ComputeGUI.session_parameters_dict["buffers_ready_to_load"]:
            time.sleep(0.02)
        for i in range(2):
            ComputeGUI.session_parameters_dict["visual_data_update_ready"] = True
            while ComputeGUI.session_parameters_dict["visual_data_update_ready"]:
                time.sleep(0.02)
    prev_j=0
    prev_time=0
    if len(ComputeGUI.session_parameters_dict["expr_result"]["iter"])>0:
        prev_j=ComputeGUI.session_parameters_dict["expr_result"]["iter"][-1]
        prev_time=ComputeGUI.session_parameters_dict["expr_result"]["time"][-1]
    Ts = time.time()

    if not BatchMode:
        while cond < stopCond and not (ComputeGUI.session_parameters_dict["stop_computation"]):
            while ComputeGUI.session_parameters_dict["pause_computation"]:
                time.sleep(0.05)
            try:
                Mesh_boundary_conditions = create_boundary_conditions(ComputeGUI.saveable_parameters_dict["boundary_types_table"], Time)
                #print(Mesh_boundary_conditions[0])
                Bounds_cp = cp.asarray(Mesh_boundary_conditions)
                #print(f"----------------{j}--------------------{cond}/{stopCond}")
                if j % 2 == 0:
                    graphEvenIter.launch(stream=stream)
                else:
                    graphOddIter.launch(stream=stream)
                stream.synchronize()

                dt_real = np.float32(dt_real_gpu.get())
                res = res_gpu.get()
                tmpT += dt_real
                Time = np.float32(Total_time_gpu.get())
                if tmpT > TUpdate and Disp:
                    if j % 2 == 0:
                        graphEvenColor.launch(stream=stream)
                        if calculate_expressions:
                            all_expr_results = np.empty(0)
                            pre_expressions_values_dict=compute_pre_expressions(Time, dt_real, ref_p, ref_ro, mu, g, ref_c, ref_T)
                            if num_cuda_expr > 0:
                                if is_viscous_flow:
                                    ExprCUDA((1,), (num_cuda_expr,), (
                                    ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_new_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                    ExprRes, gradU, gradV, gradT))
                                else:
                                    ExprCUDA((1,), (num_cuda_expr,), (
                                    ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_new_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                    ExprRes))
                                all_expr_results = ExprRes.get()
                            for i in range(len(all_expr_results)):
                                line_integral_results_dict[list(line_integral_results_dict.keys())[i]]=all_expr_results[i]
                            post_expressions_values_dict=compute_post_expressions(Time, dt_real, ref_p, ref_ro, mu, g, ref_c, ref_T, pre_expressions_values_dict, line_integral_results_dict)
                    else:
                        graphOddColor.launch(stream=stream)
                        if calculate_expressions:
                            all_expr_results = np.empty(0)
                            pre_expressions_values_dict = compute_pre_expressions(Time, dt_real, ref_p, ref_ro, mu, g, ref_c, ref_T)
                            if num_cuda_expr > 0:
                                if is_viscous_flow:
                                    ExprCUDA((1,), (num_cuda_expr,), (
                                    ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                    ExprRes, gradU, gradV, gradT))
                                else:
                                    ExprCUDA((1,), (num_cuda_expr,), (
                                    ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                    ExprRes))
                                all_expr_results = ExprRes.get()
                            for i in range(len(all_expr_results)):
                                line_integral_results_dict[list(line_integral_results_dict.keys())[i]] = all_expr_results[i]
                            post_expressions_values_dict = compute_post_expressions(Time, dt_real, ref_p, ref_ro, mu, g,
                                                                                    ref_c, ref_T,
                                                                                    pre_expressions_values_dict,
                                                                                    line_integral_results_dict)
                    if calculate_expressions:
                        if len(pre_expressions_values_dict.keys())>0:
                            all_expr_results=np.concatenate((np.array(list(pre_expressions_values_dict.values())),all_expr_results))
                        if len(post_expressions_values_dict.keys()) > 0:
                            all_expr_results = np.concatenate(
                                (all_expr_results, np.array(list(post_expressions_values_dict.values()))))
                        ComputeGUI.session_parameters_dict["expr_result"]["data"].append(all_expr_results)
                        ComputeGUI.session_parameters_dict["expr_result"]["time"].append(Time+prev_time)
                        ComputeGUI.session_parameters_dict["expr_result"]["iter"].append(j+1+prev_j)

                    stream.synchronize()

                    ComputeGUI.session_parameters_dict["visual_data_update_ready"] = True
                    while ComputeGUI.session_parameters_dict["visual_data_update_ready"]:
                        time.sleep(0.001)
                    tmpT = 0
                j += 1
                if ct == "Time":
                    cond = Time
                elif ct == "Iter":
                    cond = j
                elif ct == "Residual":
                    cond = -max(res)
                ComputeGUI.window.GUIEmitter.data_generated.emit(str(Time), str(dt_real), str(j), str(res), str(time.time() - Ts))
            except Exception as e:
                print(e)
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                ComputeGUI.session_parameters_dict["stop_computation"] = True
                ComputeGUI.session_parameters_dict["computation_stopped"] = True
                return
    else:
        while cond < stopCond and not (ComputeGUI.session_parameters_dict["stop_computation"]):
            while ComputeGUI.session_parameters_dict["pause_computation"]:
                time.sleep(0.05)
            try:
                graphT.launch(stream=stream)
                stream.synchronize()
                # Mesh_boundary_conditions = create_boundary_conditions(ComputeGUI.saveable_parameters_dict["boundary_types_table"], np.float32(Total_time_gpu.get()))
                # Bounds_cp = cp.asarray(Mesh_boundary_conditions)
                # graphEvenIter.launch(stream=stream)
                # stream.synchronize()
                # Mesh_boundary_conditions = create_boundary_conditions(ComputeGUI.saveable_parameters_dict["boundary_types_table"], np.float32(Total_time_gpu.get()))
                # Bounds_cp = cp.asarray(Mesh_boundary_conditions)
                # graphOddIter.launch(stream=stream)
                # stream.synchronize()


                dt_real = np.float32(dt_real_gpu.get())
                res = res_gpu.get()
                tmpT += np.float32(Total_time_gpu.get()) - Time
                Time = np.float32(Total_time_gpu.get())
                if Disp and tmpT > TUpdate:
                    tmpT=0
                    graphEvenColor.launch(stream=stream)
                    if calculate_expressions:
                        all_expr_results = np.empty(0)
                        pre_expressions_values_dict = compute_pre_expressions(Time, dt_real, ref_p, ref_ro, mu, g, ref_c, ref_T)
                        if num_cuda_expr > 0:
                            if is_viscous_flow:
                                ExprCUDA((1,), (num_cuda_expr,), (
                                ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_new_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                ExprRes, gradU, gradV, gradT))
                            else:
                                ExprCUDA((1,), (num_cuda_expr,), (
                                ref_T, ref_c, ref_ro, g, L_cp, Normals_cp, U_new_cp, cell_from_face_cp, BoundFacesGroups_cp,
                                ExprRes))
                            all_expr_results = ExprRes.get()
                        for i in range(len(all_expr_results)):
                            line_integral_results_dict[list(line_integral_results_dict.keys())[i]] = all_expr_results[i]
                        post_expressions_values_dict = compute_post_expressions(Time, dt_real, ref_p, ref_ro, mu, g,
                                                                                ref_c, ref_T,
                                                                                pre_expressions_values_dict,
                                                                                line_integral_results_dict)
                        if len(pre_expressions_values_dict.keys()) > 0:
                            all_expr_results = np.concatenate((np.array(list(pre_expressions_values_dict.values())), all_expr_results))
                        if len(post_expressions_values_dict.keys()) > 0:
                            all_expr_results = np.concatenate((all_expr_results,np.array(list(post_expressions_values_dict.values()))))
                        ComputeGUI.session_parameters_dict["expr_result"]["data"].append(all_expr_results)
                        ComputeGUI.session_parameters_dict["expr_result"]["time"].append(Time+prev_time)
                        ComputeGUI.session_parameters_dict["expr_result"]["iter"].append(j + int(TurboN / 2) * 2 + 2+prev_j)
                        print(all_expr_results)
                    stream.synchronize()
                    ComputeGUI.session_parameters_dict["visual_data_update_ready"] = True
                    while ComputeGUI.session_parameters_dict["visual_data_update_ready"]:
                        time.sleep(0.001)


                j += int(TurboN / 2) * 2 #+ 2
                print(j, time.time() - Ts, Time, dt_real)
                if ct == "Time":
                    cond = Time
                elif ct == "Iter":
                    cond = j
                elif ct == "Residual":
                    cond = -max(res)
                ComputeGUI.window.GUIEmitter.data_generated.emit(str(Time),str(dt_real),str(j),str(res),str(time.time() - Ts))
            except Exception as e:
                print(e)
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                ComputeGUI.session_parameters_dict["stop_computation"] = True
                ComputeGUI.session_parameters_dict["computation_stopped"] = True
                return
    if j % 2 == 0:
        computation_result = U_new_cp.get()
    else:
        computation_result = U_cp.get()
    ComputeGUI.session_parameters_dict["computation_result"] = computation_result
    if Disp:
        if j % 2 == 0:
            graphEvenColor.launch(stream=stream)
        else:
            graphOddColor.launch(stream=stream)
        stream.synchronize()

        ComputeGUI.session_parameters_dict["visual_data_update_ready"] = True
        while ComputeGUI.session_parameters_dict["visual_data_update_ready"]:
            time.sleep(0.001)


    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    ComputeGUI.session_parameters_dict["stop_computation"] = True
    ComputeGUI.session_parameters_dict["computation_stopped"] = True
    #print(ComputeGUI.session_parameters_dict["expr_result"])

def compute_existing_expression_variables(Time, d_time, ref_p, ref_ro, mu, g, ref_c, ref_T):
    variables = {"g": str(g), "ref_p": str(ref_p), "ref_ro": str(ref_ro), "mu": str(mu), "t": str(Time),
                 "dt": str(d_time)}
    boundary_types_table = ComputeGUI.saveable_parameters_dict["boundary_types_table"]
    functions = {"ro_b": lambda i, t: eval(boundary_types_table[int(i)][1]),
                 "u_b": lambda i, t: eval(boundary_types_table[int(i)][2]),
                 "v_b": lambda i, t: eval(boundary_types_table[int(i)][3]),
                 "p_b": lambda i, t: eval(boundary_types_table[int(i)][4]),
                 "T_b": lambda i, t: g * eval(
                     "(" + boundary_types_table[int(i)][4] + ")" + "/(" + boundary_types_table[int(i)][
                         1] + ")") * ref_T / ref_c ** 2}
    # print((boundary_types_table[int(1)][4])+"/"+(boundary_types_table[int(1)][1]))
    for key in ("dyn_visc_bulk", "dyn_visc", "therm_cond"):
        if "T" in str(ComputeGUI.saveable_parameters_dict[key]) or "ro" in str(
                ComputeGUI.saveable_parameters_dict[key]):
            functions[key] = eval("lambda T, ro:" + ComputeGUI.saveable_parameters_dict[key])
        else:
            variables[key] = str(ComputeGUI.saveable_parameters_dict[key])
    for key in ("u0", "v0", "p0"):
        if "x" in str(ComputeGUI.saveable_parameters_dict[key]) or "y" in str(ComputeGUI.saveable_parameters_dict[key]):
            functions[key] = eval("lambda x, y:" + ComputeGUI.saveable_parameters_dict[key])
        else:
            variables[key] = ComputeGUI.saveable_parameters_dict[key]

    for key in ("ro0",):
        if "x" in str(ComputeGUI.saveable_parameters_dict[key][0]) or "y" in str(
                ComputeGUI.saveable_parameters_dict[key][0]):
            functions[key] = eval("lambda x, y:" + ComputeGUI.saveable_parameters_dict[key][0])
        else:
            variables[key] = str(ComputeGUI.saveable_parameters_dict[key][0])

    if "x" in str(ComputeGUI.saveable_parameters_dict["ro0"]) or "y" in str(ComputeGUI.saveable_parameters_dict["ro0"]):
        if "x" in str(ComputeGUI.saveable_parameters_dict["p0"]) or "y" in str(
                ComputeGUI.saveable_parameters_dict["p0"]):
            functions["T0"] = lambda x, y: g * functions["p0"](x, y) / functions["ro0"](x, y) * ref_T / ref_c ** 2
        else:
            functions["T0"] = lambda x, y: g * float(variables["p0"]) / functions["ro0"](x, y) * ref_T / ref_c ** 2
    else:
        if "x" in str(ComputeGUI.saveable_parameters_dict["p0"]) or "y" in str(
                ComputeGUI.saveable_parameters_dict["p0"]):
            functions["T0"] = lambda x, y: g * functions["p0"](x, y) / float(variables["ro0"]) * ref_T / ref_c ** 2
        else:
            variables["T0"] = str(g * float(variables["p0"]) / float(variables["ro0"]) * ref_T / ref_c ** 2)
    return variables, functions
def compute_pre_expressions(Time, d_time, ref_p, ref_ro, mu, g, ref_c, ref_T):
    variables, functions=compute_existing_expression_variables(Time, d_time, ref_p, ref_ro, mu, g, ref_c, ref_T)
    expressions = {}
    for i in range(len(ComputeGUI.saveable_parameters_dict["table_pre_expressions"])):
        expressions[ComputeGUI.saveable_parameters_dict["table_pre_expressions"][i][0]]=ComputeGUI.saveable_parameters_dict["table_pre_expressions"][i][1]
    expression_values = TextExpressions.compute_expressions(expressions, variables, functions)
    return expression_values

def compute_post_expressions(Time, d_time, ref_p, ref_ro, mu, g, ref_c, ref_T, pre_expressions, line_integrals):
    variables, functions=compute_existing_expression_variables(Time, d_time, ref_p, ref_ro, mu, g, ref_c, ref_T)
    for key in pre_expressions.keys():
        variables[key]= str(pre_expressions[key])
    for key in line_integrals.keys():
        variables[key] = str(line_integrals[key])
    expressions = {}
    for i in range(len(ComputeGUI.saveable_parameters_dict["table_post_expressions"])):
        expressions[ComputeGUI.saveable_parameters_dict["table_post_expressions"][i][0]]=ComputeGUI.saveable_parameters_dict["table_post_expressions"][i][1]
    #print(variables)
    expression_values = TextExpressions.compute_expressions(expressions, variables, functions)
    return expression_values