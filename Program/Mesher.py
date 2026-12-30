import random
import matplotlib.pyplot as plt
import json
import copy
from multiprocessing import Process, Manager
import numba
from numba import prange
from numba.typed import List
import math
import time
import numpy as np
from TriangWorker import generate_poisson_disk_samplesNP_inGrid_worker, generate_worker


def Normalize(V):
    MaxX, MaxY = np.max(V, axis=0)
    MinX, MinY = np.min(V, axis=0)
    dx = MinX
    dy = MinY
    scale = max(MaxX - MinX, MaxY - MinY)
    New_V = (np.copy(V) - np.array([dx, dy])) / scale
    return New_V, dx, dy, scale


def DeNormalize(V, dx, dy, scale):
    New_V = np.copy(V) * scale + np.array([dx, dy])
    return New_V


def InitialReorder(V, BoundFacesGroups, Div):
    Grid = [[[] for j in range(Div)] for i in range(Div)]
    for i in range(len(V)):
        Grid[int((V[i][0] - 0.0001) * Div)][int((V[i][1] - 0.0001) * Div)].append(V[i])
    New_V = []
    for i in range(Div):
        for j in range(Div):
            J = j
            if i % 2 == 1:
                J = Div - j - 1
            New_V.extend(Grid[i][J])
    New_V = np.array(New_V)
    for i in range(len(BoundFacesGroups)):
        for j in range(len(BoundFacesGroups[i])):
            BoundFacesGroups[i][j][0] = find_index2d(New_V, V[BoundFacesGroups[i][j][0]])
            BoundFacesGroups[i][j][1] = find_index2d(New_V, V[BoundFacesGroups[i][j][1]])
    return New_V, BoundFacesGroups


@numba.njit
def PointLoc(point, Vert, Cells, NeighbourCells, start, prec):
    n = np.array([0, 0, 1])
    starttmp = start
    while True:
        stEl = Cells[start]
        p1, p2, p3 = [Vert[i] for i in stEl]
        n1 = np.cross(p2 - p1, n)[:2]
        n2 = np.cross(p3 - p2, n)[:2]
        n3 = np.cross(p1 - p3, n)[:2]
        if PointInElementN(point, p1, p2, p3, n1, n2, n3, n, prec):
            return start
        else:
            stP = (p1 + p2 + p3) / 3
            vec = point - stP
            C = [np.dot(vec, n1), np.dot(vec, n2), np.dot(vec, n3)]
            Dir = C.index(max(C))
            start = NeighbourCells[start][Dir]


@numba.njit
def PointInElement(point, p1, p2, p3, n=np.array([0, 0, 1])):
    n1 = np.cross(n, p2 - p1)[:2]
    n2 = np.cross(n, p3 - p2)[:2]
    n3 = np.cross(n, p1 - p3)[:2]
    d1 = np.sign(np.dot(p1 - point, n1))
    d2 = np.sign(np.dot(p2 - point, n2))
    d3 = np.sign(np.dot(p3 - point, n3))
    D = abs(d1 + d2 + d3)
    if D == 2 or D == 3:
        return True
    else:
        return False


@numba.njit
def PointInElementN(point, p1, p2, p3, n1, n2, n3, n=np.array([0, 0, 1]), prec=0.00000001):
    d1 = np.sign(0 if abs(
        np.dot(p1 - point, n1) / (np.dot(p1 - point, p1 - point) * np.dot(n1, n1)) ** (1 / 2)) < prec else np.dot(
        p1 - point, n1))
    d2 = np.sign(0 if abs(
        np.dot(p2 - point, n2) / (np.dot(p2 - point, p2 - point) * np.dot(n2, n2)) ** (1 / 2)) < prec else np.dot(
        p2 - point, n2))
    d3 = np.sign(0 if abs(
        np.dot(p3 - point, n3) / (np.dot(p3 - point, p3 - point) * np.dot(n3, n3)) ** (1 / 2)) < prec else np.dot(
        p3 - point, n3))

    D = abs(d1 + d2 + d3)
    if D == 2 or D == 3:
        return True
    else:
        return False


@numba.njit
def insertPoint(Loc, point, i, ElNumber, Nodes, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell,
                bound_node_faces):
    Faces[3 + 3 * i] = [i + 3, Cells[Loc][1]]
    Faces[4 + 3 * i] = [Cells[Loc][2], i + 3]
    Faces[5 + 3 * i] = [Cells[Loc][0], i + 3]
    if Cells[Loc][1] in {1, 2, 0}:
        bound_node_faces = np.append(bound_node_faces, 3 + 3 * i)
    if Cells[Loc][2] in {1, 2, 0}:
        bound_node_faces = np.append(bound_node_faces, 4 + 3 * i)
    if Cells[Loc][0] in {1, 2, 0}:
        bound_node_faces = np.append(bound_node_faces, 5 + 3 * i)
    cell_from_face[3 + 3 * i] = [ElNumber, Loc]
    cell_from_face[4 + 3 * i] = [ElNumber, ElNumber + 1]
    cell_from_face[5 + 3 * i] = [ElNumber + 1, Loc]

    cell_from_face[face_from_cell[Loc][0]] = [NeighbourCells[Loc][0] if NeighbourCells[Loc][0] != -10 else Loc, Loc]
    cell_from_face[face_from_cell[Loc][1]] = [NeighbourCells[Loc][1] if NeighbourCells[Loc][1] != -10 else ElNumber,
                                              ElNumber]
    cell_from_face[face_from_cell[Loc][2]] = [NeighbourCells[Loc][2] if NeighbourCells[Loc][2] != -10 else ElNumber + 1,
                                              ElNumber + 1]

    face_from_cell[ElNumber] = [3 + 3 * i, face_from_cell[Loc][1], 4 + 3 * i]
    face_from_cell[ElNumber + 1] = [4 + 3 * i, face_from_cell[Loc][2], 5 + 3 * i]
    face_from_cell[Loc] = [5 + 3 * i, face_from_cell[Loc][0], 3 + 3 * i]

    Nodes[i + 3] = point
    Cells[ElNumber] = [i + 3, Cells[Loc][1], Cells[Loc][2]]
    NeighbourCells[ElNumber] = [Loc, NeighbourCells[Loc][1], ElNumber + 1]
    if NeighbourCells[Loc][1] != -10:
        NeighbourCells[NeighbourCells[Loc][1]][find_index(NeighbourCells[NeighbourCells[Loc][1]], Loc)] = ElNumber
    Cells[ElNumber + 1] = [i + 3, Cells[Loc][2], Cells[Loc][0]]
    NeighbourCells[ElNumber + 1] = [ElNumber, NeighbourCells[Loc][2], Loc]
    if NeighbourCells[Loc][2] != -10:
        NeighbourCells[NeighbourCells[Loc][2]][find_index(NeighbourCells[NeighbourCells[Loc][2]], Loc)] = ElNumber + 1
    Cells[Loc] = [i + 3, Cells[Loc][0], Cells[Loc][1]]
    NeighbourCells[Loc] = [ElNumber + 1, NeighbourCells[Loc][0], ElNumber]
    return Loc, ElNumber, ElNumber + 1, bound_node_faces


@numba.njit
def find_index(array, value):
    for idx in range(len(array)):
        if array[idx] == value:
            return idx
    return -100


@numba.njit
def find_index2d(array, value, prec=0):
    for idx1 in range(len(array)):
        tmp = True
        for idx2 in range(len(array[idx1])):
            if abs(array[idx1][idx2] - value[idx2]) > prec:
                tmp = False
                break
        if tmp == True:
            return idx1
    return -100

@numba.njit
def CheckDelSwap(v0, v1, v2, v3, prec):
    v13 = v1 - v3
    v23 = v2 - v3
    v10 = v1 - v0
    v20 = v2 - v0
    v0m = ((v10[0] ** 2 + v10[1] ** 2) * (v20[0] ** 2 + v20[1] ** 2)) ** (1 / 2)
    v3m = ((v13[0] ** 2 + v13[1] ** 2) * (v23[0] ** 2 + v23[1] ** 2)) ** (1 / 2)
    # if v10[0]*v20[1]-v10[1]*v20[0]==0:
    #     return True
    cosA = (v13[0] * v23[0] + v13[1] * v23[1]) / v3m
    cosB = (v10[0] * v20[0] + v10[1] * v20[1]) / v0m
    # print("cos",cosA,cosB)
    if cosA >= -0.0000001 and cosB >= -prec:
        return False
    elif cosA < -0.0000001 and cosB < -prec:
        return True

    sinA = (v13[0] * v23[1] - v13[1] * v23[0]) / v3m
    sinB = (v20[0] * v10[1] - v20[1] * v10[0]) / v0m
    sinAB = sinA * cosB + sinB * cosA
    # print("sin",sinA,sinB,sinAB)
    if sinAB < -prec:
        return True
    else:
        return False


@numba.njit
def Swap(e1, e2, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell, bound_node_faces):
    OpSide1 = find_index(NeighbourCells[e1], e2)
    v1 = (OpSide1 - 1) % 3
    OpSide2 = find_index(NeighbourCells[e2], e1)
    v2 = (OpSide2 - 1) % 3

    if Cells[e1][v1] in {0, 1, 2} or Cells[e2][v2] in {0, 1, 2}:
        if not (Faces[face_from_cell[e1][OpSide1]][0] in {0, 1, 2}) and not (
                Faces[face_from_cell[e1][OpSide1]][1] in {0, 1, 2}):
            bound_node_faces = np.append(bound_node_faces, face_from_cell[e1][OpSide1])
    elif Faces[face_from_cell[e1][OpSide1]][0] in {0, 1, 2} or Faces[face_from_cell[e1][OpSide1]][1] in {0, 1, 2}:
        bound_node_faces = np.delete(bound_node_faces, find_index(bound_node_faces, face_from_cell[e1][(v1 + 1) % 3]))

    Faces[face_from_cell[e1][OpSide1]] = [Cells[e1][v1], Cells[e2][v2]]

    cell_from_face[face_from_cell[e1][v1]] = [e2, NeighbourCells[e1][v1] if NeighbourCells[e1][v1] != -10 else e2]
    cell_from_face[face_from_cell[e2][v2]] = [e1, NeighbourCells[e2][v2] if NeighbourCells[e2][v2] != -10 else e1]

    f11 = face_from_cell[e1][v1]
    face_from_cell[e1] = [face_from_cell[e1][OpSide1], face_from_cell[e2][v2], face_from_cell[e1][(v1 - 1) % 3]]
    face_from_cell[e2] = [face_from_cell[e1][0], f11, face_from_cell[e2][(v2 - 1) % 3]]

    if NeighbourCells[e1][v1] != -10:
        NeighbourCells[NeighbourCells[e1][v1]][find_index(NeighbourCells[NeighbourCells[e1][v1]], e1)] = e2
    if NeighbourCells[e2][v2] != -10:
        NeighbourCells[NeighbourCells[e2][v2]][find_index(NeighbourCells[NeighbourCells[e2][v2]], e2)] = e1

    check = []
    check_tmp = [NeighbourCells[e1][v1], NeighbourCells[e1][(v1 - 1) % 3], NeighbourCells[e2][v2],
                 NeighbourCells[e2][(v2 - 1) % 3]]
    for ch in check_tmp:
        if ch != -10:
            check.append(ch)

    old_e1 = Cells[e1].copy()
    old_e2 = Cells[e2].copy()
    old_Ne1 = NeighbourCells[e1].copy()
    old_Ne2 = NeighbourCells[e2].copy()

    Cells[e1] = [old_e1[v1], old_e2[v2], old_e1[(v1 - 1) % 3]]
    NeighbourCells[e1] = [e2, old_Ne2[v2], old_Ne1[(v1 - 1) % 3]]

    Cells[e2] = [old_e2[v2], old_e1[v1], old_e2[(v2 - 1) % 3]]
    NeighbourCells[e2] = [e1, old_Ne1[v1], old_Ne2[(v2 - 1) % 3]]
    return check, bound_node_faces


@numba.njit
def CheckGridDel(Nodes, Cells, NeighbourCells, txt=False, prec=0.0000001):
    NonD = 0
    for curE in range(len(Cells)):
        if txt:
            if curE % 1000 == 0:
                print(f"{curE + 1}/{len(Cells)}")
        for Ne in NeighbourCells[curE]:
            if Ne != -10:
                OpSide1 = find_index(NeighbourCells[curE], Ne)
                v0 = (OpSide1 - 1) % 3
                OpSide2 = find_index(NeighbourCells[Ne], curE)
                v3 = (OpSide2 - 1) % 3
                v2 = (v0 + 1) % 3
                v1 = (v0 - 1) % 3

                v0 = Nodes[Cells[curE][v0]]
                v2 = Nodes[Cells[curE][v2]]
                v1 = Nodes[Cells[curE][v1]]
                v3 = Nodes[Cells[Ne][v3]]
                swap = CheckDelSwap(v0, v1, v2, v3, prec)
                if swap:
                    NonD += 1
    return NonD


@numba.njit
def BuildLoop(V, Nodes, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell, bound_node_faces, prec):
    start = 0
    for i in range(len(V)):
        if i % 5000 == 0:
            print(i)
        point = V[i]

        Loc = PointLoc(point, Nodes, Cells, NeighbourCells, start, prec)

        e1, e2, e3, bound_node_faces = insertPoint(Loc, point, i, 2 * i + 1, Nodes, Cells, NeighbourCells, Faces,
                                                   cell_from_face, face_from_cell, bound_node_faces)
        # print(nodes[:10],cells[:10],NeighbourCells[:10],faces[:10])
        stack = [e1, e2, e3]
        while stack:

            curE = stack.pop()
            for Ne in NeighbourCells[curE]:
                if Ne != -10:
                    OpSide1 = find_index(NeighbourCells[curE], Ne)
                    v0 = (OpSide1 - 1) % 3
                    OpSide2 = find_index(NeighbourCells[Ne], curE)
                    v3 = (OpSide2 - 1) % 3
                    v2 = (v0 + 1) % 3
                    v1 = (v0 - 1) % 3

                    v0 = Nodes[Cells[curE][v0]]
                    v2 = Nodes[Cells[curE][v2]]
                    v1 = Nodes[Cells[curE][v1]]
                    v3 = Nodes[Cells[Ne][v3]]
                    swap = CheckDelSwap(v0, v1, v2, v3, prec)
                    if swap:
                        # print(v0,v1,v2,v3)
                        check, bound_node_faces = Swap(curE, Ne, Cells, NeighbourCells, Faces, cell_from_face,
                                                       face_from_cell, bound_node_faces)
                        stack.extend(check)
                        break

        start = Loc
    return bound_node_faces


def Triang(V, BoundFacesGroups, CavityP, prec, nface_of_cell_=False, nnode_of_face_=False, BoundNodes_=False,
           BNode_from_node_=False,
           BoundCells_=False, Cell_to_Face_Interpolants_=False, face_from_node_=False, cell_from_node_=False,
           Cell_Normal_Dist_=False,
           Cell_to_Node_Interpolants_=False, Faces_Vec_=False, Cell_Dist_Vec_=False, Cell_Dist_=False,
           Cell_Skew_Dist_=False):
    V, dx, dy, scale = Normalize(V)
    if len(CavityP) > 0:
        CavityP = (CavityP - np.array([dx, dy])) / scale
    V, BoundFacesGroups = InitialReorder(V, BoundFacesGroups, 10)
    for i in range(len(BoundFacesGroups)):
        for j in range(len(BoundFacesGroups[i])):
            BoundFacesGroups[i][j][0] += 3
            BoundFacesGroups[i][j][1] += 3

    a = 200
    Nodes = np.zeros((len(V) + 3, 2))
    Nodes[0] = [0.5 - a / 2, 0.5 - a * 3 ** (1 / 2) / 6]
    Nodes[1] = [0.5 + a / 2, 0.5 - a * 3 ** (1 / 2) / 6]
    Nodes[2] = [0.5, 0.5 + a * 3 ** (1 / 2) / 3]
    Cells = np.ones((1 + 2 * len(V), 3), dtype=int) * (-10)
    Cells[0] = [0, 1, 2]

    Faces = np.ones((3 + 3 * len(V), 2), dtype=int) * (-10)
    Faces[0] = [0, 1]
    Faces[1] = [1, 2]
    Faces[2] = [2, 0]
    face_from_cell = np.ones((1 + 2 * len(V), 3), dtype=int) * (-10)
    face_from_cell[0] = [0, 1, 2]
    cell_from_face = np.ones((3 + 3 * len(V), 2), dtype=int) * (-10)
    cell_from_face[0] = [0, 0]
    cell_from_face[1] = [0, 0]
    cell_from_face[2] = [0, 0]

    bound_node_faces = np.array([0, 1, 2], dtype=np.int64)

    NeighbourCells = np.zeros((1 + 2 * len(V), 3), dtype=int)
    NeighbourCells[0] = [-10, -10, -10]
    ts = time.time()
    bound_node_faces = BuildLoop(V, Nodes, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell,
                                 bound_node_faces, prec)
    print(ts - time.time())
    ts = time.time()
    BoundFacesGroups = ConstrainedTriang(BoundFacesGroups, face_from_cell, Nodes, Faces, Cells, NeighbourCells,
                                         cell_from_face, bound_node_faces, prec)
    print(ts - time.time())

    Nodes = DeNormalize(Nodes, dx, dy, scale)
    if len(CavityP) > 0:
        CavityP = CavityP * scale + np.array([dx, dy])

    BoundFacesGroups_tmp = List()
    for i in range(len(BoundFacesGroups)):
        BoundFacesGroups_tmp.append(np.array(BoundFacesGroups[i]))
    BoundFacesGroups = BoundFacesGroups_tmp

    Nodes, Cells, NeighbourCells, Faces = np.array(Nodes), np.array(Cells, np.int32), np.array(NeighbourCells,
                                                                                               np.int32), np.array(
        Faces, np.int32)
    face_from_cell, cell_from_face, CavityP = np.array(face_from_cell, np.int32), np.array(cell_from_face,
                                                                                           np.int32), np.array(CavityP)
    ts = time.time()
    Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, BoundNodes, BNode_from_node, BoundFaces, BFace_from_face, BoundCells, BCell_from_cell, CellCentre, Normals, Normals_sign, BoundFacesGroups = DelMainTriangle_bnf(
        Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, bound_node_faces, BoundFacesGroups,
        CavityP)
    print(ts - time.time())
    ts = time.time()
    returnDict = {"nodes": Nodes, "cells": Cells, "NeighbourCells": NeighbourCells, "faces": Faces, "normals": Normals,
                  "normals_signs": Normals_sign,
                  "boundary_faces_groups": BoundFacesGroups, "CellCentre": CellCentre, "face_from_cell": face_from_cell,
                  "cell_from_face": cell_from_face,
                  "boundary_face_from_face": BFace_from_face, "boundary_cell_from_cell": BCell_from_cell, "boundary_faces": BoundFaces,
                  "cavity_points": CavityP}
    returnDict["is_mixed_mesh"] = False
    Faces_Areas, Faces_Vec = Find_Faces_Areas_and_Vec(Faces, Nodes, Normals)
    Cells_Volumes = Find_Cells_Volumes(Cells, Nodes)
    returnDict["Faces_Areas"] = Faces_Areas
    returnDict["Cells_Volumes"] = Cells_Volumes
    if Faces_Vec_:
        returnDict["Faces_Vec"] = Faces_Vec
    if BoundNodes_:
        returnDict["BoundNodes"] = BoundNodes
    if BNode_from_node_:
        returnDict["BNode_from_node"] = BNode_from_node
    returnDict["BoundCells"] = BoundCells

    if nface_of_cell_:
        nface_of_cell = np.ones((len(Cells)), dtype=int) * 3
        returnDict["nface_of_cell"] = nface_of_cell
    if nnode_of_face_:
        nnode_of_face = np.ones((len(Faces)), dtype=int) * 2
        returnDict["nnode_of_face"] = nnode_of_face
    if Cell_to_Face_Interpolants_:
        Cell_to_Face_Interpolants = Find_Cell_to_Face_Interpolants(Nodes, Faces, cell_from_face, CellCentre,
                                                                   weight_func_lin)
        returnDict["Cell_to_Face_Interpolants"] = Cell_to_Face_Interpolants
    face_from_node, cell_from_node = NodeConnectivity(Nodes, Faces, Cells)
    returnDict["face_from_node"] = face_from_node
    returnDict["cell_from_node"] = cell_from_node
    if Cell_Normal_Dist_:
        Cell_Normal_Dist = Find_Cell_Normal_Dist(Normals, cell_from_face, CellCentre, BFace_from_face, Faces, Nodes)
        returnDict["Cell_Normal_Dist"] = Cell_Normal_Dist
    if Cell_to_Node_Interpolants_:
        Cell_to_Node_Interpolants = Find_Cell_to_Node_Interpolants(Nodes, cell_from_node, CellCentre, weight_func_lin)
        returnDict["Cell_to_Node_Interpolants"] = Cell_to_Node_Interpolants
    if Cell_Dist_Vec_ or Cell_Dist_:
        Cell_Dist_Vec, Cell_Dist = Find_Cell_Dist(Normals, cell_from_face, CellCentre, BFace_from_face, Faces, Nodes)
        if Cell_Dist_Vec_:
            returnDict["Cell_Dist_Vec"] = Cell_Dist_Vec
        if Cell_Dist_:
            returnDict["Cell_Dist"] = Cell_Dist
    if Cell_Skew_Dist_:
        if not (Cell_Dist_Vec_ or Cell_Dist_):
            Cell_Dist_Vec, Cell_Dist = Find_Cell_Dist(Normals, cell_from_face, CellCentre, BFace_from_face, Faces,
                                                      Nodes)
        Cell_Skew_Dist = Find_Cell_Skew_Dist(Faces_Vec, Cell_Dist_Vec, Cell_Dist)
        returnDict["Cell_Skew_Dist"] = Cell_Skew_Dist
    print(ts - time.time())
    return returnDict


def ConstrainedTriang(BoundFacesGroups, face_from_cell, Nodes, Faces, Cells, NeighbourCells, cell_from_face,
                      bound_node_faces, prec):
    print("CONSTRAINTS")
    BoundFacesGroups_new = [[0] * len(BoundFacesGroups[i]) for i in range(len(BoundFacesGroups))]
    face_from_node, cell_from_node = NodeConnectivity(Nodes, Faces, Cells)
    for i in range(len(BoundFacesGroups)):
        print(f"{i}/{len(BoundFacesGroups)}, faces {len(BoundFacesGroups[i])}")
        for k in range(len(BoundFacesGroups[i])):
            InMesh = False
            v1 = BoundFacesGroups[i][k][0]
            v2 = BoundFacesGroups[i][k][1]
            for j in range(len(cell_from_node[v1])):
                cell = cell_from_node[v1][j]
                if cell != -1:
                    if v2 in Cells[cell]:
                        InMesh = True
                        break
                    else:
                        indV1 = find_index(Cells[cell], v1)
                        if segmPointDir(Nodes[v2], Nodes[v1], Nodes[Cells[cell][(indV1 + 1) % 3]],
                                        prec=0) == 1 and segmPointDir(Nodes[v2], Nodes[Cells[cell][(indV1 - 1) % 3]],
                                                                      Nodes[v1], prec=0) == 1:
                            Tr = cell
                            break

            if InMesh:
                pass
            else:
                NewFaces = []
                IntersectionsCells = [Tr]
                IntersectionsFacesInds = [[]]
                IntersectionsFaces = []
                while True:
                    if v2 in Cells[Tr]:
                        break
                    for j in range(3):
                        if segmPointDir(Nodes[v2], Nodes[Cells[Tr][j]], Nodes[Cells[Tr][(j + 1) % 3]], prec=0) == -1:
                            if segmInters(Nodes[v1], Nodes[v2], Nodes[Cells[Tr][j]], Nodes[Cells[Tr][(j + 1) % 3]],
                                          prec=0):
                                NextTr = NeighbourCells[Tr][j]
                                # IntersectionsCells.append(Tr)
                                IntersectionsFacesInds[-1].append(j)
                                IntersectionsCells.append(NextTr)
                                IntersectionsFacesInds.append([find_index(NeighbourCells[NextTr], Tr)])
                                IntersectionsFaces.append(face_from_cell[Tr][j])
                                Tr = NextTr

                while len(IntersectionsFaces) != 0:
                    f = IntersectionsFaces[0]

                    tr1, tr2 = cell_from_face[f][0], cell_from_face[f][1]
                    ind1 = find_index(face_from_cell[tr1], f)
                    ind2 = find_index(face_from_cell[tr2], f)
                    v1 = Cells[tr1][(ind1 - 1) % 3]
                    v2 = Cells[tr1][ind1]
                    v3 = Cells[tr2][(ind2 - 1) % 3]
                    v4 = Cells[tr2][ind2]
                    conv = ConvexQuad(Nodes[v1], Nodes[v2], Nodes[v3], Nodes[v4], prec=0)
                    if conv:
                        face_from_node[v1].append(f)
                        face_from_node[v3].append(f)
                        face_from_node[v2].pop(face_from_node[v2].index(f))
                        face_from_node[v4].pop(face_from_node[v4].index(f))

                        Swap(tr1, tr2, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell, bound_node_faces)

                        if segmInters(Nodes[BoundFacesGroups[i][k][0]], Nodes[BoundFacesGroups[i][k][1]],
                                      Nodes[Faces[f][0]], Nodes[Faces[f][1]], prec=0):

                            IntersectionsFaces.append(IntersectionsFaces[0])
                            IntersectionsFaces = IntersectionsFaces[1:]
                        else:
                            NewFaces.append(IntersectionsFaces[0])
                            IntersectionsFaces = IntersectionsFaces[1:]

                    else:
                        IntersectionsFaces.append(IntersectionsFaces[0])
                        IntersectionsFaces = IntersectionsFaces[1:]
                sw = 1
                while sw != 0:
                    sw = 0
                    for j in range(len(NewFaces)):
                        f = NewFaces[j]
                        if not (np.any([[Faces[f][0], Faces[f][1]] in BoundFacesGroups[m] for m in
                                        range(len(BoundFacesGroups))])) and not (
                        np.any([[Faces[f][1], Faces[f][0]] in BoundFacesGroups[m] for m in
                                range(len(BoundFacesGroups))])):
                            # if not([faces[f][0],faces[f][1]] in boundary_faces_groups) and not([faces[f][1],faces[f][0]] in boundary_faces_groups):
                            tr1 = cell_from_face[f][0]
                            tr2 = cell_from_face[f][1]
                            OpSide1 = find_index(NeighbourCells[tr1], tr2)
                            v0 = (OpSide1 - 1) % 3
                            OpSide2 = find_index(NeighbourCells[tr2], tr1)
                            v3 = (OpSide2 - 1) % 3
                            v2 = (v0 + 1) % 3
                            v1 = (v0 - 1) % 3

                            v0 = Nodes[Cells[tr1][v0]]
                            v2 = Nodes[Cells[tr1][v2]]
                            v1 = Nodes[Cells[tr1][v1]]
                            v3 = Nodes[Cells[tr2][v3]]
                            swap = CheckDelSwap(v0, v1, v2, v3, prec)
                            if swap:
                                ind1 = find_index(face_from_cell[tr1], f)
                                ind2 = find_index(face_from_cell[tr2], f)
                                vv1 = Cells[tr1][(ind1 - 1) % 3]
                                vv2 = Cells[tr1][ind1]
                                vv3 = Cells[tr2][(ind2 - 1) % 3]
                                vv4 = Cells[tr2][ind2]
                                face_from_node[vv1].append(f)
                                face_from_node[vv3].append(f)
                                face_from_node[vv2].pop(face_from_node[vv2].index(f))
                                face_from_node[vv4].pop(face_from_node[vv4].index(f))

                                Swap(tr1, tr2, Cells, NeighbourCells, Faces, cell_from_face, face_from_cell,
                                     bound_node_faces)
                                sw += 1

    face_from_node, cell_from_node = NodeConnectivity(Nodes, Faces, Cells)
    for i in range(len(BoundFacesGroups)):
        for k in range(len(BoundFacesGroups[i])):
            InMesh = False
            v1 = BoundFacesGroups[i][k][0]
            v2 = BoundFacesGroups[i][k][1]
            for j in range(len(cell_from_node[v1])):
                cell = cell_from_node[v1][j]
                if cell != -1:
                    if v2 in Cells[cell]:
                        InMesh = True
                        if (find_index(Cells[cell], v1) + 1) % 3 == find_index(Cells[cell], v2):
                            BoundFacesGroups_new[i][k] = face_from_cell[cell][find_index(Cells[cell], v1)]
                        else:
                            BoundFacesGroups_new[i][k] = face_from_cell[cell][find_index(Cells[cell], v2)]
                        break
            if not (InMesh):
                print("notInMesh", i, BoundFacesGroups[k][i], Nodes[BoundFacesGroups[k][i]])
    return BoundFacesGroups_new


@numba.njit
def segmInters(A1, A2, B1, B2, prec=0):
    A1A2 = A2 - A1
    A2B2 = B2 - A2
    A2B1 = B1 - A2
    B1B2 = B2 - B1
    B2A1 = A1 - B2
    p1 = (A1A2[0] * A2B2[1] - A1A2[1] * A2B2[0]) * (A1A2[0] * A2B1[1] - A1A2[1] * A2B1[0])
    p2 = -(B1B2[0] * A2B2[1] - B1B2[1] * A2B2[0]) * (B1B2[0] * B2A1[1] - B1B2[1] * B2A1[0])
    if p1 < prec and p2 < prec:
        return True
    else:
        return False


@numba.njit
def segmPointDir(P, A, B, prec=0):
    AB = B - A
    AP = P - A
    p = AB[0] * AP[1] - AB[1] * AP[0]
    if p < -prec:
        return -1
    elif abs(p) <= prec:
        return 0
    else:
        return 1


@numba.njit
def ConvexQuad(v1, v2, v3, v4, prec=0):
    s = np.zeros((4, 2))
    s[0] = v2 - v1
    s[1] = v3 - v2
    s[2] = v4 - v3
    s[3] = v1 - v4
    p = s[3][0] * s[0][1] - s[3][1] * s[0][0]
    conv = True
    for i in range(3):
        p1 = s[i][0] * s[i + 1][1] - s[i][1] * s[i + 1][0]
        if p * p1 <= -prec:
            conv = False
            break
    return conv



# @numba.njit
def DelMainTriangle_bnf_old(Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, bound_node_faces,
                            BoundFacesGroups, CavityP):
    # bound_node_faces=sorted(np.unique(bound_node_faces))

    Del = numba.typed.List.empty_list(numba.types.int64)
    BoundCells = np.array([], dtype=np.int64)
    BoundFaces = np.array([], dtype=np.int64)
    BoundNodes = np.array([], dtype=np.int64)
    stack = List()
    stack.append(0)
    print(CavityP)
    for p in CavityP:
        tr = PointLoc(p, Nodes, Cells, NeighbourCells, 0, 0.0000001)
        print("p", p, tr)
        print(Nodes[Cells[tr]])
        for f in face_from_cell[tr]:
            Cond = False
            for m in range(len(BoundFacesGroups)):
                if f in BoundFacesGroups[m]:
                    Cond = True
                    break
            # if not(np.any([f in boundary_faces_groups[m] for m in range(len(boundary_faces_groups))])):
            if not (Cond):
                stack.append(f)
                break
    print(stack)

    while len(stack) > 0:
        f = stack.pop()
        Cond = False
        for m in range(len(BoundFacesGroups)):
            if f in BoundFacesGroups[m]:
                Cond = True
                break
        # if not(np.any([f in boundary_faces_groups[m] for m in range(len(boundary_faces_groups))])):
        if not (Cond):
            cells = cell_from_face[f]
            for cell in cells:
                if not (cell in Del):
                    Del.append(cell)
                    stack.extend(face_from_cell[cell])
                    for nb in NeighbourCells[cell]:
                        if nb != -10:
                            BoundCells = np.append(BoundCells, nb)
                            BoundFaces = np.append(BoundFaces, face_from_cell[nb][find_index(NeighbourCells[nb], cell)])
                            NeighbourCells[nb][find_index(NeighbourCells[nb], cell)] = -10
                    Cells[cell] = [-10, -10, -10]

    bound_node_faces = []
    for i in range(len(Del)):
        cell = Del[i]
        for j in range(3):
            if NeighbourCells[cell][j] == -10:
                bound_node_faces.append(face_from_cell[cell][j])
    print(len(Del), len(Cells))
    bound_node_faces = sorted(bound_node_faces)
    for i in range(len(bound_node_faces)):
        Faces[bound_node_faces[i]] = [-10, -10]

    Del = sorted(Del)
    tmp = []
    BoundCells = np.unique(BoundCells)
    for i in range(len(BoundCells)):
        if Cells[BoundCells[i]][0] == -10:
            tmp.append(i)
    BoundCells = np.delete(BoundCells, tmp)
    tmp = []
    BoundFaces = np.unique(BoundFaces)
    for i in range(len(BoundFaces)):
        if Faces[BoundFaces[i]][0] == -10:
            tmp.append(i)
    BoundFaces = np.delete(BoundFaces, tmp)
    for i in range(len(BoundFaces)):
        for j in range(2):
            if not (Faces[BoundFaces[i]][j] in BoundNodes):
                BoundNodes = np.append(BoundNodes, Faces[BoundFaces[i]][j])
    BoundNodes = np.unique(BoundNodes)
    for i in range(len(BoundFaces)):
        tmp = cell_from_face[BoundFaces[i]][0] if Cells[cell_from_face[BoundFaces[i]][0]][0] != -10 else \
        cell_from_face[BoundFaces[i]][1]
        cell_from_face[BoundFaces[i]] = [tmp, tmp]

    print(len(Faces), len(bound_node_faces), len(BoundFaces))

    for i in range(len(BoundFacesGroups)):
        BoundFacesGroups[i] = np.array(BoundFacesGroups[i])
    Faces = Faces - 3
    Cells = Cells - 3
    BoundNodes = BoundNodes - 3

    cell_from_face -= np.searchsorted(Del, cell_from_face)
    NeighbourCells -= np.searchsorted(Del, NeighbourCells)
    BoundCells -= np.searchsorted(Del, BoundCells)
    BoundFaces -= np.searchsorted(bound_node_faces, BoundFaces)
    face_from_cell -= np.searchsorted(bound_node_faces, face_from_cell)

    Nodes = Nodes[3:]

    Cells = np.delete(Cells, Del, axis=0)
    NeighbourCells = np.delete(NeighbourCells, Del, axis=0)
    face_from_cell = np.delete(face_from_cell, Del, axis=0)
    Faces = np.delete(Faces, bound_node_faces, axis=0)
    for i in range(len(BoundFacesGroups)):
        BoundFacesGroups[i] -= np.searchsorted(bound_node_faces, BoundFacesGroups[i])
    cell_from_face = np.delete(cell_from_face, bound_node_faces, axis=0)

    UselessVert = Nodes.copy()
    UsedVert = []
    for i in range(len(Faces)):
        UsedVert.append(Faces[i][0])
        UsedVert.append(Faces[i][1])
    UsedVert = sorted(np.unique(UsedVert))
    UselessVert = np.delete(np.array(range(len(Nodes))), UsedVert)
    Faces -= np.searchsorted(UselessVert, Faces)
    Cells -= np.searchsorted(UselessVert, Cells)
    BoundNodes -= np.searchsorted(UselessVert, BoundNodes)
    Nodes = np.delete(Nodes, UselessVert, axis=0)

    BFace_from_face = np.ones((len(Faces)), dtype=np.int64) * (-1)
    BFace_from_face[BoundFaces] = range(len(BoundFaces))
    BCell_from_cell = np.zeros((len(Cells)), dtype=np.int64) * (-1)
    BCell_from_cell[BoundCells] = range(len(BoundCells))
    BNode_from_node = np.zeros((len(Nodes)), dtype=np.int64) * (-1)
    BNode_from_node[BoundNodes] = range(len(BoundNodes))

    CellCentre = np.sum(Nodes[Cells], axis=1) / 3

    Normals = np.zeros((len(Faces), 2))
    for i in range(len(Faces)):
        Normals[i] = np.array(
            [Nodes[Faces[i][1]][1] - Nodes[Faces[i][0]][1], Nodes[Faces[i][0]][0] - Nodes[Faces[i][1]][0]])
        Normals[i] = Normals[i] / np.sum(Normals[i] ** 2) ** (1 / 2)
        v = CellCentre[cell_from_face[i][1]] - Nodes[Faces[i][0]]
        if v[0] * Normals[i][0] + v[1] * Normals[i][1] < 0:
            Normals[i] = -Normals[i]
    Normals_sign = np.ones((len(Cells), 3), dtype=int)
    for i in range(len(Cells)):
        for j in range(3):
            if cell_from_face[face_from_cell[i][j]][1] == i:  # norm in
                Normals_sign[i][j] = -1
    return Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, BoundNodes, BNode_from_node, BoundFaces, BFace_from_face, BoundCells, BCell_from_cell, CellCentre, Normals, Normals_sign, BoundFacesGroups



@numba.njit
def FacesInBoundFaces(f, BoundFacesGroups):
    Cond = False
    for m in range(len(BoundFacesGroups)):
        if f in BoundFacesGroups[m]:
            Cond = True
            break
    return Cond


@numba.njit
def numba_delete(array, idx):
    idxs = idx.copy()
    shape = (array.shape[0] - len(idxs),) + array.shape[1:]
    New_array = np.zeros(shape, dtype=array.dtype)
    Mask_array = np.ones(len(array), dtype=np.int8)
    Mask_array[idxs] = 0
    j = 0
    for i in range(len(array)):
        if Mask_array[i] == 1:
            New_array[j] = array[i]
            j += 1
    return New_array


@numba.njit(parallel=True)
def numba_searchsorted(idxs, array):
    new_array = np.zeros((len(array)), np.int64)
    li = len(idxs)
    for i in prange(len(array)):
        low, high = 0, li
        val = array[i]
        while low < high:
            mid = (low + high) // 2
            if idxs[mid] < val:
                low = mid + 1
            else:
                high = mid
        new_array[i] = low
    return new_array


@numba.njit(parallel=True)
def numba_searchsorted2D(idxs, array):
    new_array = np.zeros(array.shape, np.int64)
    li = len(idxs)
    L1 = array.shape[0]
    L2 = array.shape[1]
    for i in prange(L1):
        for j in prange(L2):
            low, high = 0, li
            val = array[i][j]
            while low < high:
                mid = (low + high) // 2
                if idxs[mid] < val:
                    low = mid + 1
                else:
                    high = mid
            new_array[i][j] = low
    return new_array


@numba.njit
def numba_unique(array):
    sorted_array = np.sort(array)
    New_array = np.zeros(len(array), dtype=array.dtype)
    New_array[0] = sorted_array[0]
    j = 1
    for i in range(1, len(sorted_array)):
        if sorted_array[i] != sorted_array[i - 1]:
            New_array[j] = sorted_array[i]
            j += 1
    return New_array[:j]


@numba.njit
def DelMainTriangle_bnf(Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, bound_node_faces,
                        BoundFacesGroups, CavityP):
    DelCells = numba.typed.List.empty_list(numba.types.int32)
    DelFaces = numba.typed.List.empty_list(numba.types.int32)
    DelNodes = numba.typed.List.empty_list(numba.types.int32)
    BoundCells = numba.typed.List.empty_list(numba.types.int32)
    BoundNodes = numba.typed.List.empty_list(numba.types.int32)
    # boundary_faces=numba.typed.List.empty_list(numba.types.int64 )

    for i in range(len(BoundFacesGroups)):
        for j in range(len(BoundFacesGroups[i])):
            f = BoundFacesGroups[i][j]
            if not (Faces[f][0] in BoundNodes):
                BoundNodes.append(Faces[f][0])
            if not (Faces[f][1] in BoundNodes):
                BoundNodes.append(Faces[f][1])

    BFL = 0
    for i in range(len(BoundFacesGroups)):
        BFL += len(BoundFacesGroups[i])
    BoundFaces = np.zeros((BFL), np.int32)
    k = 0
    for i in range(len(BoundFacesGroups)):
        for j in range(len(BoundFacesGroups[i])):
            BoundFaces[k] = BoundFacesGroups[i][j]
            k += 1

    stack = List()  # numba.typed.List.empty_list(numba.types.int32)
    for i in range(len(Cells)):
        if 0 in Cells[i]:
            cell = np.int32(i)
            break
    stack.append(cell)
    for p in CavityP:
        cell = PointLoc(p, Nodes, Cells, NeighbourCells, 0, 0.0000001)
        stack.append(cell)
    tmp_i=0
    while len(stack) > 0:
        tmp_i+=1
        if tmp_i%10000==0:
            print(tmp_i)
        cell = stack.pop()
        if not (cell in DelCells):
            DelCells.append(cell)
            for i in range(3):
                f = face_from_cell[cell][i]
                nb = NeighbourCells[cell][i]
                if not (FacesInBoundFaces(f, BoundFacesGroups)):
                    # if not(f in DelFaces):
                    DelFaces.append(f)
                    if nb != -10:
                        # if not(nb in DelCells) and not(nb in stack):
                        stack.append(nb)
                else:
                    if nb != -10:
                        fi = find_index(NeighbourCells[nb], cell)
                        if fi != -100:
                            NeighbourCells[nb][fi] = -10
                        cell_from_face[f][0] = nb
                        cell_from_face[f][1] = nb
                        # if not(nb in BoundCells):
                        BoundCells.append(nb)
            for i in range(3):
                if not (Cells[cell][i] in BoundNodes):  # and not(cells[cell][i] in DelNodes):
                    DelNodes.append(Cells[cell][i])

    DelCells_tmp = np.zeros((len(DelCells)), np.int32)
    for i in range(len(DelCells)):
        DelCells_tmp[i] = DelCells[i]
    DelCells = DelCells_tmp
    DelFaces_tmp = np.zeros((len(DelFaces)), np.int32)
    for i in range(len(DelFaces)):
        DelFaces_tmp[i] = DelFaces[i]
    DelFaces = DelFaces_tmp
    DelNodes_tmp = np.zeros((len(DelNodes)), np.int32)
    for i in range(len(DelNodes)):
        DelNodes_tmp[i] = DelNodes[i]
    DelNodes = DelNodes_tmp

    BoundCells_tmp = np.zeros((len(BoundCells)), np.int32)
    for i in range(len(BoundCells)):
        BoundCells_tmp[i] = BoundCells[i]
    BoundCells = BoundCells_tmp
    BoundNodes_tmp = np.zeros((len(BoundNodes)), np.int32)
    for i in range(len(BoundNodes)):
        BoundNodes_tmp[i] = BoundNodes[i]
    BoundNodes = BoundNodes_tmp

    BoundCells = numba_unique(BoundCells)
    DelNodes = numba_unique(DelNodes)
    DelFaces = numba_unique(DelFaces)
    DelCells = np.sort(DelCells)
    # DelFaces=np.sort(DelFaces)
    # DelNodes=np.sort(DelNodes)
    # return 0
    # print(len(cells),len(DelCells),len(BoundCells))
    # print(len(faces),len(DelFaces),len(boundary_faces))
    # print(len(nodes),len(DelNodes),len(BoundNodes))

    Cells = numba_delete(Cells, DelCells)
    NeighbourCells = numba_delete(NeighbourCells, DelCells)
    face_from_cell = numba_delete(face_from_cell, DelCells)
    Faces = numba_delete(Faces, DelFaces)
    cell_from_face = numba_delete(cell_from_face, DelFaces)
    Nodes = numba_delete(Nodes, DelNodes)

    BoundCells -= numba_searchsorted(DelCells, BoundCells)
    BoundFaces -= numba_searchsorted(DelFaces, BoundFaces)
    BoundNodes -= numba_searchsorted(DelNodes, BoundNodes)

    NeighbourCells -= numba_searchsorted2D(DelCells, NeighbourCells)
    cell_from_face -= numba_searchsorted2D(DelCells, cell_from_face)
    face_from_cell -= numba_searchsorted2D(DelFaces, face_from_cell)
    Cells -= numba_searchsorted2D(DelNodes, Cells)
    Faces -= numba_searchsorted2D(DelNodes, Faces)
    for i in range(len(BoundFacesGroups)):
        BoundFacesGroups[i] -= numba_searchsorted(DelFaces, BoundFacesGroups[i])

    BFace_from_face = np.ones((len(Faces)), dtype=np.int32) * (-1)
    tmp = np.zeros((len(BoundFaces)), np.int32)
    for i in prange(len(tmp)):
        tmp[i] = i
    BFace_from_face[BoundFaces] = tmp
    BCell_from_cell = np.ones((len(Cells)), dtype=np.int32) * (-1)
    tmp = np.zeros((len(BoundCells)), np.int32)
    for i in prange(len(tmp)):
        tmp[i] = i
    BCell_from_cell[BoundCells] = tmp
    BNode_from_node = np.ones((len(Nodes)), dtype=np.int32) * (-1)
    tmp = np.zeros((len(BoundNodes)), np.int32)
    for i in prange(len(tmp)):
        tmp[i] = i
    BNode_from_node[BoundNodes] = tmp
    CellCentre = np.zeros((len(Cells), 2), np.float64)
    for i in prange(len(CellCentre)):
        p1 = Nodes[Cells[i][0]]
        p2 = Nodes[Cells[i][1]]
        p3 = Nodes[Cells[i][2]]
        CellCentre[i][0] = (p1[0] + p2[0] + p3[0]) / 3
        CellCentre[i][1] = (p1[1] + p2[1] + p3[1]) / 3

    Normals = np.zeros((len(Faces), 2), np.float64)

    for i in range(len(Faces)):
        Normals[i][0] = Nodes[Faces[i][1]][1] - Nodes[Faces[i][0]][1]
        Normals[i][1] = Nodes[Faces[i][0]][0] - Nodes[Faces[i][1]][0]
        Normals[i] = Normals[i] / np.sum(Normals[i] ** 2) ** (1 / 2)
        v = CellCentre[cell_from_face[i][1]] - Nodes[Faces[i][0]]
        if v[0] * Normals[i][0] + v[1] * Normals[i][1] < 0:
            Normals[i] = -Normals[i]
    Normals_sign = np.ones((len(Cells), 3), dtype=np.int32)
    for i in range(len(Cells)):
        for j in range(3):
            if cell_from_face[face_from_cell[i][j]][1] == i:  # norm in
                Normals_sign[i][j] = -1
    return Nodes, Cells, NeighbourCells, Faces, face_from_cell, cell_from_face, BoundNodes, BNode_from_node, BoundFaces, BFace_from_face, BoundCells, BCell_from_cell, CellCentre, Normals, Normals_sign, BoundFacesGroups



def PlotAllCells(Nodes, Faces, Cells, Normals, CellCentre, Dims=[0, 0, 0, 0], txt=False, Norm=True):
    fig, ax = plt.subplots()
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.set_title("Mesh")
    for i in range(len(Faces)):
        fcs_points = [Nodes[f] for f in Faces[i]]
        X, Y = np.array_split(np.array(fcs_points), 2, axis=1)
        if Dims == [0, 0, 0, 0] or (Dims[0] < X[0] < Dims[1] and Dims[2] < Y[0] < Dims[3]):
            plt.plot(X, Y, color=[1, 0, 0], linewidth=0.5)

    if Dims != [0, 0, 0, 0]:
        plt.axis(Dims)
        r = max(Dims[1] - Dims[0], Dims[3] - Dims[2]) / 60
    else:
        Dims = [i * 1.05 for i in plt.axis()]
        plt.axis(Dims)
    r = max(Dims[1] - Dims[0], Dims[3] - Dims[2]) / 60
    N = max(Dims[1] - Dims[0], Dims[3] - Dims[2]) / 40
    for i in range(len(Faces)):
        if txt:
            fcs_points = [Nodes[f] for f in Faces[i]]
            X, Y = np.array_split(np.array(fcs_points), 2, axis=1)
            X = sum(X) / 2 - r * Normals[i][0]
            Y = sum(Y) / 2 - r * Normals[i][1]
            if Dims[0] < X < Dims[1] and Dims[2] < Y < Dims[3]:
                ax.text(X, Y, f"F{i}", fontsize=8, ha='center', va='center', color=[0, 0, 1])
        if Norm:
            Norm_points = (Nodes[Faces[i][0]] + Nodes[Faces[i][1]]) / 2
            Norm_points = [Norm_points, Norm_points + N * Normals[i]]
            X, Y = np.array_split(np.array(Norm_points), 2, axis=1)
            if Dims[0] < X[0] < Dims[1] and Dims[2] < Y[0] < Dims[3]:
                plt.plot(X, Y, color=[0, 0.7, 0], linewidth=0.5)
    if txt:
        for i in range(len(Cells)):
            if Dims[0] < CellCentre[i][0] < Dims[1] and Dims[2] < CellCentre[i][1] < Dims[3]:
                ax.text(CellCentre[i][0], CellCentre[i][1], f"C{i}", fontsize=8, ha='center', va='center',
                        color=[0, 0, 1])
        for i in range(len(Nodes)):
            if Dims[0] < Nodes[i][0] < Dims[1] and Dims[2] < Nodes[i][1] < Dims[3]:
                ax.text(Nodes[i][0], Nodes[i][1], f"N{i}", fontsize=10, ha='center', va='center', color=[0, 0, 0])
    plt.show()



@numba.njit
def weight_func_lin(d):
    return 1 / d / np.sum(1 / d)


@numba.njit
def weight_func_quad(d):
    return 1 / d ** 2 / np.sum(1 / d ** 2)


@numba.njit
def Find_Cell_to_Face_Interpolants(Nodes, Faces, cell_from_face, CellCentre, weight_func):
    Cell_to_Face_Interpolants = np.zeros((len(Faces), 2))
    for i in range(len(Faces)):
        d = CellCentre[cell_from_face[i]] - np.sum(Nodes[Faces[i]], axis=0) / 2
        d = np.sum(d ** 2, axis=1) ** (1 / 2)
        Cell_to_Face_Interpolants[i] = weight_func(d)
    return Cell_to_Face_Interpolants


def Find_Cell_to_Node_Interpolants(Nodes, cell_from_node, CellCentre, weight_func):
    Cell_to_Node_Interpolants = [] * len(Nodes)
    for i in range(len(Nodes)):
        d = CellCentre[cell_from_node[i]] - Nodes[i]
        d = np.sum(d ** 2, axis=1) ** (1 / 2)
        Cell_to_Node_Interpolants.append(weight_func(d))
    return Cell_to_Node_Interpolants



def NodeConnectivity(Nodes, Faces, Cells):
    face_from_node = [] * len(Nodes)
    for i in range(len(Nodes)):
        face_from_node.append([])
    for i in range(len(Faces)):
        face_from_node[Faces[i][0]].append(i)
        face_from_node[Faces[i][1]].append(i)
    cell_from_node = [] * len(Nodes)
    for i in range(len(Nodes)):
        cell_from_node.append([])
    for i in range(len(Cells)):
        cell_from_node[Cells[i][0]].append(i)
        cell_from_node[Cells[i][1]].append(i)
        cell_from_node[Cells[i][2]].append(i)
    return face_from_node, cell_from_node


@numba.njit
def Find_Cell_Normal_Dist(Normals, cell_from_face, CellCentre, BFace_from_face, Faces, Nodes):
    Cell_Normal_Dist = np.zeros((len(Normals)))
    for i in range(len(Normals)):
        if BFace_from_face[i]:
            Cell_Normal_Dist[i] = np.dot(CellCentre[cell_from_face[i][1]] - np.sum(Nodes[Faces[i]], axis=0) / 2,
                                         Normals[i])
        else:
            Cell_Normal_Dist[i] = np.dot(CellCentre[cell_from_face[i][1]] - CellCentre[cell_from_face[i][0]],
                                         Normals[i])
    return Cell_Normal_Dist


@numba.njit
def Find_Cell_Dist(Normals, cell_from_face, CellCentre, BFace_from_face, Faces, Nodes):
    Cell_Dist = np.zeros((len(Faces)))
    Cell_Dist_Vec = np.zeros((len(Faces), 2))
    for i in range(len(Faces)):
        if BFace_from_face[i]:
            Cell_Dist_Vec[i] = CellCentre[cell_from_face[i][1]] - np.sum(Nodes[Faces[i]], axis=0) / 2
        else:
            Cell_Dist_Vec[i] = CellCentre[cell_from_face[i][1]] - CellCentre[cell_from_face[i][0]]
        if np.dot(Normals[i], Cell_Dist_Vec[i]) < 0:
            Cell_Dist_Vec[i] = -Cell_Dist_Vec[i]
        Cell_Dist[i] = np.sum(Cell_Dist_Vec[i] ** 2) ** (1 / 2)
        Cell_Dist_Vec[i] = Cell_Dist_Vec[i] / Cell_Dist[i]
    return Cell_Dist_Vec, Cell_Dist


@numba.njit
def Find_Faces_Areas_and_Vec(Faces, Nodes, Normals):
    Faces_Areas = np.zeros((len(Faces)))
    Faces_Vec = np.zeros((len(Faces), 2))
    for i in range(len(Faces)):
        Faces_Vec[i] = Nodes[Faces[i][0]] - Nodes[Faces[i][1]]
        if Normals[i][0] * Faces_Vec[i][1] - Normals[i][1] * Faces_Vec[i][0] < 0:
            Faces_Vec[i] = -Faces_Vec[i]
        Faces_Areas[i] = np.sum(Faces_Vec[i] ** 2) ** (1 / 2)
        Faces_Vec[i] = Faces_Vec[i] / Faces_Areas[i]
    return Faces_Areas, Faces_Vec


@numba.njit
def Find_Cells_Volumes(Cells, Nodes):
    Cells_Volumes = np.zeros((len(Cells)))
    for i in range(len(Cells)):
        v1 = Nodes[Cells[i][0]] - Nodes[Cells[i][1]]
        v2 = Nodes[Cells[i][2]] - Nodes[Cells[i][1]]
        Cells_Volumes[i] = (v2[0] * v1[1] - v1[0] * v2[1]) / 2
    return Cells_Volumes


@numba.njit
def Find_Cell_Skew_Dist(Faces_Vec, Cell_Dist_Vec, Cell_Dist):
    Cell_Skew_Dist = np.zeros((len(Faces_Vec)))
    for i in range(len(Faces_Vec)):
        Cell_Skew_Dist[i] = np.dot(Faces_Vec[i], Cell_Dist_Vec[i] * Cell_Dist[i])
    return Cell_Skew_Dist


@numba.njit
def lambertW(x, prec=1e-12, MaxIter=100000):
    w = 0
    for i in range(MaxIter):
        wTimesExpW = w * math.exp(w)
        wPlusOneTimesExpW = (w + 1) * math.exp(w)
        w -= (wTimesExpW - x) / (wPlusOneTimesExpW - (w + 2) * (wTimesExpW - x) / (2 * w + 2))
        if prec > abs((x - wTimesExpW) / wPlusOneTimesExpW):
            break
    return w


@numba.njit
def RoPointW(V, RoV, k, p, RefAreasS, RefAreasD, RefAreasP, minRo, maxRo):
    Ro = CheckRefAreasInside(RefAreasS, RefAreasD, RefAreasP, p)
    MaxRo = Ro
    for i in range(len(V)):
        r = ((p[0] - V[i][0]) ** 2 + (p[1] - V[i][1]) ** 2) ** (1 / 2)
        if r != 0:
            Ro = lambertW(RoV[i] * r * np.log(k)) / (r * np.log(k))
        else:
            Ro = RoV[i]
        if Ro > MaxRo:
            MaxRo = Ro
    dists = CheckRefAreasDist(RefAreasS, p)
    for i in range(len(dists)):
        r = dists[i]
        if r != 0:
            Ro = lambertW(RefAreasD[i] * r * np.log(k)) / (r * np.log(k))
        else:
            Ro = RefAreasD[i]
        if Ro > MaxRo:
            MaxRo = Ro
    return max(min(MaxRo, maxRo), minRo)


@numba.njit
def point_seg_distance(p1, p2, p):
    p1_p2 = p2 - p1
    p1_p = p - p1

    segment_len_s = p1_p2[0] * p1_p2[0] + p1_p2[1] * p1_p2[1]
    if segment_len_s == 0:
        return (p1_p[0] ** 2 + p1_p[1] ** 2) ** (1 / 2)

    t = (p1_p[0] * p1_p2[0] + p1_p[1] * p1_p2[1]) / segment_len_s

    if t < 0.0:
        nearest = p1
    elif t > 1.0:
        nearest = p2
    else:
        nearest = p1 + t * p1_p2

    dist_v = p - nearest
    distance = (dist_v[0] ** 2 + dist_v[1] ** 2) ** (1 / 2)
    return distance


@numba.njit
def CheckRefAreasDist(RefAreasS, p):
    dists = np.ones((len(RefAreasS)), np.float32) * 10e10
    for i in range(len(RefAreasS)):
        shapes = RefAreasS[i]
        for points in shapes:
            p1 = points[0]
            for j in range(1, len(points)):
                p2 = points[j]
                dist = point_seg_distance(p1, p2, p)
                if dist < dists[i]:
                    dists[i] = dist
                p1 = p2
    return dists


@numba.njit
def CheckRefAreasInside(RefAreasS, RefAreasD, RefAreasP, p):
    MaxRo = -1.0
    for i in range(len(RefAreasD)):
        inside = True
        shapes, dens, point = RefAreasS[i], RefAreasD[i], RefAreasP[i]
        for points in shapes:
            if not (inside):
                break
            p1 = points[0]
            p2 = points[1]
            pdir = compdir(p1, p2, point)
            for j in range(1, len(points)):
                if not (inside):
                    break
                p2 = points[j]
                inside = False
                if compdir(p1, p2, p) * pdir > 0:
                    inside = True
                p1 = p2
        if inside:
            MaxRo = max(dens, MaxRo)
    return MaxRo


@numba.njit(parallel=True)
def genRoV(V):
    RoV = np.zeros((len(V),), np.float32)
    for i in numba.prange(len(V)):
        MinDist = 10e20
        for j in range(len(V)):
            if i != j:
                r = ((V[j][0] - V[i][0]) ** 2 + (V[j][1] - V[i][1]) ** 2) ** (1 / 2)
                if r < MinDist:
                    MinDist = r
        RoV[i] = 1 / MinDist
    return RoV


@numba.njit(parallel=True)
def genRoGrid(V, RoV, k, Xmin, Xmax, Ymin, Ymax, Nx, Ny, RefAreasS, RefAreasD, RefAreasP, minRo, maxRo):
    RoGrid = np.zeros((Nx, Ny), np.float32)
    for ix in numba.prange(Nx):
        for iy in numba.prange(Ny):
            x = Xmin + (ix + 0.5) * (Xmax - Xmin) / Nx + 0.0000001
            y = Ymin + (iy + 0.5) * (Ymax - Ymin) / Ny + 0.0000001
            p = np.zeros((2,), np.float32)
            p[0] = x
            p[1] = y
            RoGrid[ix][iy] = RoPointW(V, RoV, k, p, RefAreasS, RefAreasD, RefAreasP, minRo, maxRo)
            # RoGrid[ix][iy]=RoPointW(V,RoV,k,x,y)
    return RoGrid


def PlotPointDensity(BigRoGrid, Xmin, Xmax, Ymax, Ymin):
    fig, ax = plt.subplots()
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.set_title("Ro")
    RoX = []
    RoY = []
    Ro = []
    Ss = []
    BGMax = np.max(BigRoGrid)
    BGMin = 0
    for i in range(len(BigRoGrid)):
        for j in range(len(BigRoGrid[0])):
            RoX.append(i)
            RoY.append(j)
            Ro.append([BigRoGrid[i][j] / BGMax, 0, 1 - BigRoGrid[i][j] / BGMax])
            Ss.append(50 / BGMax * BigRoGrid[i][j])
    RoX = Xmin + np.array(RoX) / len(BigRoGrid) * (Xmax - Xmin)
    RoY = Ymin + np.array(RoY) / len(BigRoGrid[0]) * (Ymax - Ymin)
    Ro = np.array(Ro)
    ax.scatter(RoX, RoY,
               c=Ro,
               s=Ss,
               linewidth=0,
               alpha=1,
               marker=".")
    plt.show()


@numba.njit
def compdir(p1, p2, p):
    # v1=[p2[1]-p1[1],p1[0]-p2[0]]
    # v2=[p[0]-p1[0],p[1]-p1[1]]
    return (p2[1] - p1[1]) * (p[0] - p1[0]) + (p1[0] - p2[0]) * (p[1] - p1[1])  # v1[0]*v2[0]+v1[1]*v2[1]


def ApplyRefAreas(RoGrid, RefAreas, Xmin, Xmax, Ymin, Ymax, Nx, Ny):
    for xind in range(len(RoGrid)):
        for yind in range(len(RoGrid[0])):
            x1, x2 = Xmin + xind * (Xmax - Xmin) / Nx, Xmin + (xind + 1) * (Xmax - Xmin) / Nx
            y1, y2 = Ymin + yind * (Ymax - Ymin) / Ny, Ymin + (yind + 1) * (Ymax - Ymin) / Ny
            PointsToCheck = [[x1, y1], [x1, y2], [x2, y1], [x2, y2], [(x1 + x2) / 2, (y1 + y2) / 2]]
            for i in range(len(RefAreas[1])):
                inside = True
                shapes, dens, point = RefAreas[0][i], RefAreas[1][i], RefAreas[2][i]
                for shape in shapes:
                    if not (inside):
                        break
                    points = shape
                    p1 = points[0]
                    p2 = points[1]
                    pdir = compdir(p1, p2, point)
                    for j in range(1, len(points)):
                        if not (inside):
                            break

                        p2 = points[j]
                        inside = False
                        for p in PointsToCheck:
                            if compdir(p1, p2, p) * pdir > 0:
                                inside = True
                                break
                        p1 = p2
                if inside:
                    RoGrid[xind][yind] = max(dens, RoGrid[xind][yind])
                    break
    return RoGrid


@numba.njit
def ApplyRefAreasPoint(Ro, RefAreasS, RefAreasD, RefAreasP, x, y):
    N = 100
    p = [x, y]
    for i in range(len(RefAreasD)):
        inside = True
        shapes, dens, point = RefAreasS[i], RefAreasD[i], RefAreasP[i]
        for points in shapes:
            if not (inside):
                break
            p1 = points[0]
            p2 = points[1]
            pdir = compdir(p1, p2, point)
            for j in range(1, len(points)):
                if not (inside):
                    break
                p2 = points[j]
                inside = False
                if compdir(p1, p2, p) * pdir > 0:
                    inside = True
                p1 = p2
        if inside:
            Ro = max(dens, Ro)
            break
    return Ro


def SubDivBoundsRectGrid(V, BoundFacesGroups, RoGrid, Xmin, Xmax, Ymin, Ymax, Nx, Ny):
    New_V = np.array(V)
    # print(New_V)
    New_BoundFacesGroups = copy.deepcopy(BoundFacesGroups)
    for i in range(len(BoundFacesGroups)):
        New_BoundFacesGroups[i] = list(New_BoundFacesGroups[i])
        j = 0
        while j < len(New_BoundFacesGroups[i]):
            f = New_BoundFacesGroups[i][j]
            center = (New_V[f[0]] + New_V[f[1]]) / 2
            xind, yind = int((center[0] - Xmin - 0.0001) / (Xmax - Xmin) * Nx), int(
                (center[1] - Ymin - 0.0001) / (Ymax - Ymin) * Ny)
            # c=np.argmin((CellCentre[::,0]-center[0])**2+(CellCentre[::,1]-center[1])**2)
            l = ((New_V[f[0]][0] - New_V[f[1]][0]) ** 2 + (New_V[f[0]][1] - New_V[f[1]][1]) ** 2) ** (1 / 2)
            # print(l,RoGrid[c],l/RoGrid[c])
            N = l * RoGrid[xind][yind]
            N = N if N > 1.5 else 2 if 1.3 < N < 1.5 else 1
            N = int(round(N))
            # print(N,l,RoGrid[xind][yind])
            if N > 1:
                New_BoundFacesGroups[i].pop(j)
                dl = l / N
                lp = f[0]
                for k in range(1, N):
                    Dl = dl * k
                    new_point = np.array([New_V[f[0]] + (New_V[f[1]] - New_V[f[0]]) * Dl / l])
                    New_V = np.append(New_V, new_point, axis=0)
                    New_BoundFacesGroups[i].insert(j, [lp, len(New_V) - 1])
                    lp = len(New_V) - 1
                New_BoundFacesGroups[i].insert(j, [lp, f[1]])
                j += N - 1
            else:
                j += 1
        # New_BoundFacesGroups[i]=np.array(New_BoundFacesGroups[i])

    return New_V.tolist(), New_BoundFacesGroups


def SubDivBoundsW(V, V_ro, BoundFacesGroups, q, Min_dens, Max_dens, RefAreas):
    RefAreasS, RefAreasD, RefAreasP = RefAreas
    New_V = np.array(V, np.float32)
    Vnp = np.array(V_ro, np.float32)
    RoV = genRoV(Vnp)
    New_BoundFacesGroups = copy.deepcopy(BoundFacesGroups)
    for i in range(len(BoundFacesGroups)):
        New_BoundFacesGroups[i] = list(New_BoundFacesGroups[i])
        j = 0
        while j < len(New_BoundFacesGroups[i]):
            # print(i,j)
            f = New_BoundFacesGroups[i][j]
            l = ((New_V[f[0]][0] - New_V[f[1]][0]) ** 2 + (New_V[f[0]][1] - New_V[f[1]][1]) ** 2) ** (1 / 2)
            p1 = f[0]
            p2 = f[1]
            # RoPointW(V,RoV,k,p,RefAreasS,RefAreasD,RefAreasP,minRo,maxRo)
            # if RoPointW(Vnp,RoV,q,New_V[p1][0],New_V[p1][1])<RoPointW(Vnp,RoV,q,New_V[p2][0],New_V[p2][1]):
            if RoPointW(Vnp, RoV, q, New_V[p1], RefAreasS, RefAreasD, RefAreasP, Min_dens, Max_dens) < RoPointW(Vnp,
                                                                                                                RoV, q,
                                                                                                                New_V[
                                                                                                                    p2],
                                                                                                                RefAreasS,
                                                                                                                RefAreasD,
                                                                                                                RefAreasP,
                                                                                                                Min_dens,
                                                                                                                Max_dens):
                p1, p2 = p2, p1

            p = New_V[p1]
            p_ind = p1
            Dl = 0
            dl = 1 / RoPointW(Vnp, RoV, q, p, RefAreasS, RefAreasD, RefAreasP, Min_dens, Max_dens)
            if l / dl > 1.5:
                New_BoundFacesGroups[i].pop(j)
                n = 1
                while Dl < l:
                    dl = 1 / RoPointW(Vnp, RoV, q, p, RefAreasS, RefAreasD, RefAreasP, Min_dens, Max_dens)
                    Dl += dl
                    if Dl < l - dl * 0.666:
                        new_point = np.array([New_V[p1] + (New_V[p2] - New_V[p1]) * Dl / l])
                        New_V = np.append(New_V, new_point, axis=0)
                        New_BoundFacesGroups[i].insert(j, [p_ind, len(New_V) - 1])
                        p_ind = len(New_V) - 1
                        p = new_point[0]
                        n += 1
                New_BoundFacesGroups[i].insert(j, [p_ind, p2])
                j += n
            else:
                j += 1
    # print(len(V),len(New_V.tolist()),len(boundary_faces_groups[0]),len(New_BoundFacesGroups[0]))#,New_V.tolist(),New_BoundFacesGroups[0])
    return New_V.tolist(), New_BoundFacesGroups


def genRoGridStandalone(V, Xmin, Xmax, Ymin, Ymax, Nx, Ny, q, fon=-1, maxRo=-1, RefAreas=[[], [], []]):
    RefAreasS, RefAreasD, RefAreasP = RefAreas
    Vnp = np.array(V, np.float32)
    RoV = genRoV(Vnp)
    if fon == -1:
        fon = 0
    if maxRo == -1:
        maxRo = 10e10
    # genRoGrid(V,RoV,k,Xmin,Xmax,Ymin,Ymax,Nx,Ny,RefAreasS,RefAreasD,RefAreasP,minRo,maxRo)
    RoGrid = genRoGrid(Vnp, RoV, q, Xmin, Xmax, Ymin, Ymax, Nx, Ny, RefAreasS, RefAreasD, RefAreasP, fon, maxRo)
    # if fon!=-1:
    #     RoGrid=MaxFrom2arrays2D(np.full(RoGrid.shape,fon),RoGrid)
    # if maxRo!=-1:
    #     RoGrid=MinFrom2arrays2D(np.full(RoGrid.shape,maxRo),RoGrid)
    # RoGrid=ApplyRefAreas(RoGrid,RefAreas,Xmin,Xmax,Ymin,Ymax,Nx,Ny)
    return RoGrid


def FillPoints2(V, Xmin, Xmax, Ymin, Ymax, Nx, Ny, q, att=30, fon=-1, maxRo=-1, RefAreas=[], BoundFacesGroups=[],
                Min_sample=1.0, Max_sample=1.8, BoundSubdiv=True, RoGrid=[], boundPoints=[]):
    # HasRoGrid=False
    # if len(RoGrid)>0:
    #     if len(RoGrid)==Nx and len(RoGrid[0])==Ny:
    #         HasRoGrid=True
    # if not(HasRoGrid):
    #     RoGrid=genRoGridStandalone(V,Xmin,Xmax,Ymin,Ymax,Nx,Ny,q,fon=fon,maxRo=maxRo,RefAreas=RefAreas)
    # RoGrid=ApplyRefAreas(RoGrid,RefAreas,Xmin,Xmax,Ymin,Ymax,Nx,Ny)
    if BoundSubdiv:
        # V1,BoundFacesGroups1=SubDivBoundsRectGrid(V,boundary_faces_groups,RoGrid,Xmin,Xmax,Ymin,Ymax,Nx,Ny)
        if maxRo == -1:
            maxRo = 10e20
        if fon == -1:
            fon = 0
        V1, BoundFacesGroups1 = SubDivBoundsW(V, V, BoundFacesGroups, q, fon, maxRo, RefAreas)
    else:
        V1, BoundFacesGroups1 = V, BoundFacesGroups
    # RoGrid= RoGrid*1.4
    # if maxRo!=-1:
    #     RoGrid=MinFrom2arrays2D(np.full(RoGrid.shape,maxRo),RoGrid)

    # Vtmp=V1.copy()-np.array([Xmin,Ymin])
    # points0=generate_poisson_disk_samplesNP_onepass(RoGrid,Vtmp, Xmax-Xmin, Ymax-Ymin, k=300,Min_sample=1.0,Max_sample=1.2)
    # points=generate_poisson_disk_samplesNP(RoGrid,points0, Xmax-Xmin, Ymax-Ymin, k=att,Min_sample=Min_sample,Max_sample=Max_sample)
    Vtmp = np.array(V1.copy())
    if maxRo == -1:
        maxRo = 10e20
    if fon == -1:
        fon = 0
    RefAreasS, RefAreasD, RefAreasP = RefAreas
    if len(boundPoints) > 0:
        Vnp = np.array(boundPoints, np.float32)
    else:
        Vnp = np.array(V.copy())
    RoV = genRoV(Vnp)
    points0 = generate_poisson_disk_samplesNP_W_onepass(Vnp, RoV, q, RefAreasS, RefAreasD, RefAreasP, fon, maxRo, Vtmp,
                                                        Xmax, Xmin, Ymax, Ymin, k=300, Min_sample=1.0, Max_sample=1.2)
    points = generate_poisson_disk_samplesNP_W(Vnp, RoV, q, RefAreasS, RefAreasD, RefAreasP, fon, maxRo, points0, Xmax,
                                               Xmin, Ymax, Ymin, k=att, Min_sample=Min_sample, Max_sample=Max_sample)
    # points=points+np.array([Xmin,Ymin])
    return points, V1, BoundFacesGroups1


@numba.njit
def generate_poisson_disk_samplesNP_W_onepass(Vnp, RoV, q, RefAreasS, RefAreasD, RefAreasP, Min_dens, Max_dens, V, Xmax,
                                              Xmin, Ymax, Ymin, k=30, Min_sample=1.0, Max_sample=2.0):
    # RGrid = 1/RoGrid
    # grid_width, grid_height = RoGrid.shape
    # grid_cell_x=width/(grid_width)
    # grid_cell_y=height/(grid_height)

    points = np.zeros((2 * len(V), 2), dtype=np.float32)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int32)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    t = 0
    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int32)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float32)
            points_new[:len(points)] = points
            points = points_new
        if t % 10000 == 0:
            print(t, points_num, active_points_num)
        t += 1
        idx = active_points_num - 1
        center = points[active_points[idx]]
        # cx,cy=int(center[0]/grid_cell_x), int(center[1]/grid_cell_y)
        min_dist = 1 / RoPointW(Vnp, RoV, q, center, RefAreasS, RefAreasD, RefAreasP, Min_dens,
                                Max_dens)  # RGrid[cx][cy]
        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int64)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist, Min_sample, Max_sample)
            if Xmin <= p[0] < Xmax and Ymin <= p[1] < Ymax:
                if fits(points[SP], n_sp, p, min_dist):
                    points[points_num] = p
                    # active_points[active_points_num]=points_num
                    SP[n_sp] = points_num
                    points_num += 1
                    # active_points_num+=1
                    n_sp += 1
                    break
        else:
            active_points_num -= 1
    return points[:points_num]


@numba.njit
def generate_poisson_disk_samplesNP_W(Vnp, RoV, q, RefAreasS, RefAreasD, RefAreasP, Min_dens, Max_dens, V, Xmax, Xmin,
                                      Ymax, Ymin, k=30, Min_sample=1.0, Max_sample=2.0):
    # RGrid = 1/RoGrid
    # grid_width, grid_height = RoGrid.shape
    # grid_cell_x=width/(grid_width)
    # grid_cell_y=height/(grid_height)

    points = np.zeros((2 * len(V), 2), dtype=np.float32)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int32)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    t = 0
    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int32)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float32)
            points_new[:len(points)] = points
            points = points_new
        if t % 10000 == 0:
            print(t, points_num, active_points_num)
        t += 1
        idx = active_points_num - 1
        center = points[active_points[idx]]
        # cx,cy=int(center[0]/grid_cell_x), int(center[1]/grid_cell_y)
        min_dist = 1 / RoPointW(Vnp, RoV, q, center, RefAreasS, RefAreasD, RefAreasP, Min_dens,
                                Max_dens)  # RGrid[cx][cy]
        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int32)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist, Min_sample, Max_sample)
            if Xmin <= p[0] < Xmax and Ymin <= p[1] < Ymax:
                if fits(points[SP], n_sp, p, min_dist):
                    points[points_num] = p
                    active_points[active_points_num] = points_num
                    SP[n_sp] = points_num
                    points_num += 1
                    active_points_num += 1
                    n_sp += 1
                    break
        else:
            active_points_num -= 1
    return points[:points_num]


@numba.njit
def RoGridSmooth(RoGrid, q, width, height):
    c_x = width / (len(RoGrid) - 1)
    c_y = height / (len(RoGrid[0]) - 1)
    RoGridTmp = RoGrid.copy()
    for i in range(len(RoGrid)):
        for j in range(len(RoGrid[i])):
            RoTmp = 0
            for k in range(len(RoGrid)):
                for l in range(len(RoGrid[k])):
                    ro_0 = RoGrid[k][l]
                    r = (((i - k) * c_x) ** 2 + ((j - l) * c_y) ** 2) ** (1 / 2)
                    if r == 0:
                        ro = ro_0
                    else:
                        ro = ro_0 * q / ((r - c_x / 2) * (q - 1) * ro_0 + q)
                    if ro > RoTmp:
                        RoTmp = ro
            RoGridTmp[i][j] = RoTmp
    return RoGridTmp


@numba.njit
def MaxFrom2arrays2D(A, B):
    C = np.zeros(A.shape)
    for i in range(len(A)):
        for j in range(len(A[i])):
            C[i][j] = max(A[i][j], B[i][j])
    return C


@numba.njit
def MinFrom2arrays2D(A, B):
    C = np.zeros(A.shape)
    for i in range(len(A)):
        for j in range(len(A[i])):
            C[i][j] = min(A[i][j], B[i][j])
    return C


@numba.njit
def RoPoint(V=np.empty((0, 2), dtype=np.float32)):
    Ro = 0
    D = 0
    if len(V) > 1:
        for i in range(len(V)):
            d2m1 = 100000000000
            d2m2 = 100000000000
            for j in range(len(V)):
                if i != j:
                    d2 = (V[i][0] - V[j][0]) ** 2 + (V[i][1] - V[j][1]) ** 2
                    if d2 < d2m1:
                        d2m1 = d2
                        d2m2 = d2m1
                    elif d2 < d2m2:
                        d2m2 = d2
            if d2m2 == 100000000000:
                d2m2 = d2m1
            D += d2m2 ** (1 / 2) + d2m1 ** (1 / 2)
        D = D / 2 / len(V)
        Ro = 1 / D
    return Ro


@numba.njit
def spawn_point1(p, min_dist, Min_sample=1.0, Max_sample=2.0):
    r, fi = (random.random() * (Max_sample - Min_sample) + Min_sample) * min_dist, random.random() * 2 * np.pi
    n = np.zeros((2))
    n[0] = p[0] + r * np.cos(fi)
    n[1] = p[1] + r * np.sin(fi)
    return n


@numba.njit
def generate_poisson_disk_samplesNP_onepass(RoGrid, V, width, height, k=30, Min_sample=1.0, Max_sample=2.0):
    RGrid = 1 / RoGrid
    grid_width, grid_height = RoGrid.shape
    grid_cell_x = width / (grid_width)
    grid_cell_y = height / (grid_height)

    points = np.zeros((2 * len(V), 2), dtype=np.float64)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int64)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    t = 0
    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int64)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float64)
            points_new[:len(points)] = points
            points = points_new
        if t % 10000 == 0:
            print(t, points_num, active_points_num)
        t += 1
        idx = active_points_num - 1
        center = points[active_points[idx]]
        cx, cy = int(center[0] / grid_cell_x), int(center[1] / grid_cell_y)
        min_dist = RGrid[cx][cy]
        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int64)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist, Min_sample, Max_sample)
            if 0 <= p[0] < width and 0 <= p[1] < height:
                if fits(points[SP], n_sp, p, min_dist):
                    points[points_num] = p
                    # active_points[active_points_num]=points_num
                    SP[n_sp] = points_num
                    points_num += 1
                    # active_points_num+=1
                    n_sp += 1
                    break
        else:
            active_points_num -= 1
    return points[:points_num]


@numba.njit
def generate_poisson_disk_samplesNP(RoGrid, V, width, height, k=30, Min_sample=1.0, Max_sample=2.0):
    RGrid = 1 / RoGrid
    grid_width, grid_height = RoGrid.shape
    grid_cell_x = width / (grid_width)
    grid_cell_y = height / (grid_height)

    points = np.zeros((2 * len(V), 2), dtype=np.float64)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int64)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    t = 0
    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int64)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float64)
            points_new[:len(points)] = points
            points = points_new
        if t % 10000 == 0:
            print(t, points_num, active_points_num)
        t += 1
        idx = active_points_num - 1
        center = points[active_points[idx]]
        cx, cy = int(center[0] / grid_cell_x), int(center[1] / grid_cell_y)
        min_dist = RGrid[cx][cy]
        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int64)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist, Min_sample, Max_sample)
            if 0 <= p[0] < width and 0 <= p[1] < height:
                if fits(points[SP], n_sp, p, min_dist):
                    points[points_num] = p
                    active_points[active_points_num] = points_num
                    SP[n_sp] = points_num
                    points_num += 1
                    active_points_num += 1
                    n_sp += 1
                    break
        else:
            active_points_num -= 1
    return points[:points_num]


@numba.njit
def fits(SP, n_sp, query_point, min_dist):
    md2 = min_dist ** 2
    for i in range(n_sp):
        if (SP[i][0] - query_point[0]) ** 2 + (SP[i][1] - query_point[1]) ** 2 < md2:
            return False
    return True


def PlotConstraints(V, BoundFacesGroups, Dims=[0, 0, 0, 0]):
    fig, ax = plt.subplots()
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.set_title("Const")
    for i in range(len(BoundFacesGroups)):
        for k in range(len(BoundFacesGroups[i])):
            fcs_points = [V[f] for f in BoundFacesGroups[i][k]]
            X, Y = np.array_split(np.array(fcs_points), 2, axis=1)
            plt.plot(X, Y, color=[i / (len(BoundFacesGroups) - 1), 0, 1 - i / (len(BoundFacesGroups) - 1)],
                     linewidth=0.5)
    ax.scatter(np.array(V)[:, 0], np.array(V)[:, 1],
               color=[0, 0, 0],
               s=7,
               linewidth=0,
               alpha=1,
               marker=".")
    if Dims != [0, 0, 0, 0]:
        plt.axis(Dims)
    else:
        Dims = [i * 1.05 for i in plt.axis()]
        plt.axis(Dims)
    plt.show()


def PlotPointCloud(V, Dims=[0, 0, 0, 0]):
    fig, ax = plt.subplots()
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.set_title("Const")
    ax.scatter(V[:, 0], V[:, 1],
               color=[1, 0, 0],
               s=2,
               linewidth=0,
               alpha=1,
               marker=".")

    if Dims != [0, 0, 0, 0]:
        plt.axis(Dims)
    else:
        Dims = [i * 1.05 for i in plt.axis()]
        plt.axis(Dims)
    plt.show()


def prepareBoundFacesGroup(BG, Faces, cell_from_face, Cells, N, V, point, sgn):
    ContGroups = []
    Closed = []
    while len(BG) > 0:
        ContGroups.append([BG[0]])
        Closed.append(False)
        BG = BG[1:]
        Cont = True
        while Cont:
            Cont = False
            i = 0
            while i < len(BG):
                face = BG[i]
                face_f = ContGroups[-1][0]
                face_l = ContGroups[-1][-1]
                if face[0] == face_f[0]:
                    ContGroups[-1].insert(0, [face[1], face[0]])
                    Cont = True
                    BG.pop(i)
                elif face[1] == face_f[0]:
                    ContGroups[-1].insert(0, face)
                    Cont = True
                    BG.pop(i)
                elif face[0] == face_l[1]:
                    ContGroups[-1].append(face)
                    Cont = True
                    BG.pop(i)
                elif face[1] == face_l[1]:
                    ContGroups[-1].append([face[1], face[0]])
                    Cont = True
                    BG.pop(i)
                else:
                    i += 1

        if ContGroups[-1][0][0] == ContGroups[-1][-1][1]:
            Closed[-1] = True
        face = ContGroups[-1][0]
        norm_avg = GetNormal(V, face, sgn)
        if CompareDir(norm_avg, point, V[face[0]], sgn):
            SGN = sgn
        else:
            SGN = sgn
            # SGN=-sgn
            # norm_avg[0]=-norm_avg[0]
            # norm_avg[1]=-norm_avg[1]
        v = [V[face[1]][0] - V[face[0]][0], V[face[1]][1] - V[face[0]][1]]
        if norm_avg[0] * v[1] - norm_avg[1] * v[0] < 0:
            ContGroups[-1] = ContGroups[-1][::-1]
            v1 = [V[face[1]][0] - V[face[0]][0], V[face[1]][1] - V[face[0]][1]]
            if v1[0] * v[0] + v1[1] * v[1] > 0:
                sgn = -sgn
            for i in range(len(ContGroups[-1])):
                ContGroups[-1][i] = ContGroups[-1][i][::-1]
        for i in range(len(ContGroups[-1])):
            Faces.append(ContGroups[-1][i])
            ContGroups[-1][i] = len(Faces) - 1
    ac = 0
    for g in range(len(ContGroups)):
        NF = len(ContGroups[g])
        for i in range(NF):
            cell_from_face.append([len(Cells) + i + ac, len(Cells) + i + ac])
        ac += N * NF
    # print("cell_from_face",cell_from_face)
    return ContGroups, Closed, Faces, cell_from_face, sgn


def CompareDir(vec, piv_point, point, sgn=1):
    vec1 = [piv_point[0] - point[0], piv_point[1] - point[1]]
    dot = (vec[0] * vec1[0] + vec[1] * vec1[1]) * sgn
    if dot > 0:
        return True
    else:
        return False


def GetNormal(V, face, sgn):
    p1 = V[face[0]]
    p2 = V[face[1]]
    norm = [p1[1] - p2[1], -p1[0] + p2[0]]
    L = (norm[0] ** 2 + norm[1] ** 2) ** (1 / 2)
    norm[0] = norm[0] / L * sgn
    norm[1] = norm[1] / L * sgn
    return norm


def BoundLayers(V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, BoundFacesGroup, k, h0, N, point, sgn,
                ComprStr=1, SafetyMargin=1):
    ContGroups, Closed, Faces, cell_from_face, sgn = prepareBoundFacesGroup(BoundFacesGroup.copy(), Faces,
                                                                            cell_from_face, Cells, N, V, point, sgn)
    # print(ContGroups,Closed)
    TotalH = h0 * (k ** N - 1) / (k - 1)
    Sides = []

    NewBoundFacesGroup = []
    for g in range(len(ContGroups)):
        Compr = []
        Normals = []
        G = ContGroups[g].copy()
        new_G = G.copy()
        cl = Closed[g]
        if not (cl):
            Sides.append([])
            Sides.append([])
        NF = len(G)
        if cl:
            face = Faces[G[-1]]
            next_face = Faces[G[0]]
            norm = GetNormal(V, face, sgn)
            if CompareDir(norm, point, V[face[1]], sgn):
                SGN = sgn
            else:
                SGN = sgn
                # SGN=-sgn
                # norm[0]=-norm[0]
                # norm[1]=-norm[1]

            norm_avg = norm.copy()

            next_norm = GetNormal(V, next_face, SGN)

            p = V[face[1]].copy()
            p1 = V[face[0]].copy()
            p2 = V[next_face[1]].copy()
            d1 = ((p[0] - p1[0]) ** 2 + (p[1] - p1[1]) ** 2) ** (1 / 2)
            d2 = ((p[0] - p2[0]) ** 2 + (p[1] - p2[1]) ** 2) ** (1 / 2)
            if d1 < d2:
                dir = [p2[0] - p[0], p2[1] - p[1]]
                p2[0] = p[0] + dir[0] * d1 / d2
                p2[1] = p[1] + dir[1] * d1 / d2
            elif d2 < d1:
                dir = [p1[0] - p[0], p1[1] - p[1]]
                p1[0] = p[0] + dir[0] * d2 / d1
                p1[1] = p[1] + dir[1] * d2 / d1
            if abs(norm[0] * next_norm[1] - norm[1] * next_norm[0]) > 0.00001:
                t2 = (norm[0] * (p2[1] - p1[1]) - norm[1] * (p2[0] - p1[0])) / (
                            norm[1] * next_norm[0] - next_norm[1] * norm[0])
                if t2 > 0:
                    distVec = [next_norm[0] * t2, next_norm[1] * t2]
                    dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                    if dist < TotalH * SafetyMargin:
                        Compr.append(0)

            norm_avg[0] = (norm_avg[0] + next_norm[0])
            norm_avg[1] = (norm_avg[1] + next_norm[1])
            L = (norm_avg[0] ** 2 + norm_avg[1] ** 2) ** (1 / 2)
            norm_avg[0] = norm_avg[0] / L
            norm_avg[1] = norm_avg[1] / L
            ncos = norm[0] * norm_avg[0] + norm[1] * norm_avg[1]
            norm_avg[0] = norm_avg[0] / ncos
            norm_avg[1] = norm_avg[1] / ncos
            Normals.append(norm_avg)
        else:
            face = Faces[G[0]]
            norm_avg = GetNormal(V, face, sgn)
            if CompareDir(norm_avg, point, V[face[0]], sgn):
                SGN = sgn
            else:
                SGN = sgn
                # SGN=-sgn
                # norm_avg[0]=-norm_avg[0]
                # norm_avg[1]=-norm_avg[1]
            Normals.append(norm_avg)
        for i in range(0, NF):
            if i < NF - 1 or not (cl):
                face = Faces[G[i]]
                next_face = Faces[G[(i + 1) % NF]]

                norm = GetNormal(V, face, SGN)
                norm_avg = norm.copy()

                if i < NF - 1:
                    next_norm = GetNormal(V, next_face, SGN)

                    p = V[face[1]].copy()
                    p1 = V[face[0]].copy()
                    p2 = V[next_face[1]].copy()
                    d1 = ((p[0] - p1[0]) ** 2 + (p[1] - p1[1]) ** 2) ** (1 / 2)
                    d2 = ((p[0] - p2[0]) ** 2 + (p[1] - p2[1]) ** 2) ** (1 / 2)
                    if d1 < d2:
                        dir = [p2[0] - p[0], p2[1] - p[1]]
                        p2[0] = p[0] + dir[0] * d1 / d2
                        p2[1] = p[1] + dir[1] * d1 / d2
                    elif d2 < d1:
                        dir = [p1[0] - p[0], p1[1] - p[1]]
                        p1[0] = p[0] + dir[0] * d2 / d1
                        p1[1] = p[1] + dir[1] * d2 / d1
                    if abs(norm[0] * next_norm[1] - norm[1] * next_norm[0]) > 0.00001:
                        t2 = (norm[0] * (p2[1] - p1[1]) - norm[1] * (p2[0] - p1[0])) / (
                                    norm[1] * next_norm[0] - next_norm[1] * norm[0])
                        if t2 > 0:
                            distVec = [next_norm[0] * t2, next_norm[1] * t2]
                            dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                            if dist < TotalH * SafetyMargin:
                                Compr.append(i + 1)

                    norm_avg[0] = (norm_avg[0] + next_norm[0])
                    norm_avg[1] = (norm_avg[1] + next_norm[1])
                    L = (norm_avg[0] ** 2 + norm_avg[1] ** 2) ** (1 / 2)
                    norm_avg[0] = norm_avg[0] / L
                    norm_avg[1] = norm_avg[1] / L
                    ncos = norm[0] * norm_avg[0] + norm[1] * norm_avg[1]
                    norm_avg[0] = norm_avg[0] / ncos
                    norm_avg[1] = norm_avg[1] / ncos

                Normals.append(norm_avg)

        K = (k ** N - 1) / (k - 1)
        H0 = [h0] * len(Normals)
        LN = len(Normals)
        for c in Compr:

            c1 = (c + 1) % LN
            c2 = (c - 1) % LN
            i = (c - 1) % NF
            face = Faces[G[i]]
            next_face = Faces[G[(i + 1) % NF]]
            n1 = Normals[c]
            vec1 = [V[next_face[1]][0] - V[next_face[0]][0], V[next_face[1]][1] - V[next_face[0]][1]]
            l = (vec1[0] ** 2 + vec1[1] ** 2) ** (1 / 2)
            vec1[0] = vec1[0] / l
            vec1[1] = vec1[1] / l
            l = (n1[0] ** 2 + n1[1] ** 2) ** (1 / 2)
            n1_1 = [n1[0] / l + vec1[0] * ComprStr, n1[1] / l + vec1[1] * ComprStr]
            l = (n1_1[0] ** 2 + n1_1[1] ** 2) ** (1 / 2)
            n1_1[0] = n1_1[0] / l
            n1_1[1] = n1_1[1] / l

            vec2 = [V[face[0]][0] - V[face[1]][0], V[face[0]][1] - V[face[1]][1]]
            l = (vec2[0] ** 2 + vec2[1] ** 2) ** (1 / 2)
            vec2[0] = vec2[0] / l
            vec2[1] = vec2[1] / l
            l = (n1[0] ** 2 + n1[1] ** 2) ** (1 / 2)
            n1_2 = [n1[0] / l + vec2[0] * ComprStr, n1[1] / l + vec2[1] * ComprStr]
            l = (n1_2[0] ** 2 + n1_2[1] ** 2) ** (1 / 2)
            n1_2[0] = n1_2[0] / l
            n1_2[1] = n1_2[1] / l

            n2 = Normals[c1]
            p1 = V[face[1]]
            p2 = V[next_face[1]]

            n1 = n1_1
            det = n1[1] * n2[0] - n2[1] * n1[0]

            if abs(det) > 0:
                t2 = (n1[0] * (p2[1] - p1[1]) - n1[1] * (p2[0] - p1[0])) / det

                if t2 > 0:
                    h0_ = H0[c1]
                    distVec = [n2[0] * t2, n2[1] * t2]
                    dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                    h0_ = min(dist / K, h0_)
                    H0[c1] = h0_
                    H0[c] = min(h0_, H0[c])

            n2 = Normals[c2]
            p2 = V[face[0]]
            n1 = n1_2
            det = n1[1] * n2[0] - n2[1] * n1[0]
            if abs(det) > 0:
                t2 = (n1[0] * (p2[1] - p1[1]) - n1[1] * (p2[0] - p1[0])) / det

                if t2 > 0:
                    h0_ = H0[c2]
                    distVec = [n2[0] * t2, n2[1] * t2]
                    dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                    h0_ = min(dist / K, h0_)
                    H0[c2] = min(h0_, H0[c1])
                    H0[c1] = min(h0_, H0[c1])
                    H0[c] = min(h0_, H0[c])

            n1 = n1_1
            # c1+=1
            if cl:
                c1 = c1 % LN
            j = 0
            Cond = True if 0 < c1 < LN else False
            while Cond:
                j += 1
                next_face = Faces[G[(c1) % NF]]
                n2 = Normals[c1]
                p2 = V[next_face[1]]

                CC = False
                det = n1[1] * n2[0] - n2[1] * n1[0]
                if abs(det) > 0:
                    t2 = (n1[0] * (p2[1] - p1[1]) - n1[1] * (p2[0] - p1[0])) / det
                    if t2 > 0:
                        h0_ = H0[(c1 + 1) % LN]
                        distVec = [n2[0] * t2, n2[1] * t2]
                        dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                        if dist / K < h0_:
                            h0_ = dist / K
                            CC = True
                        H0[(c1 + 1) % LN] = h0_
                c1 += 1
                if cl:
                    c1 = c1 % LN
                Cond = (True if CC else False) and (True if 0 < c1 < NF else False) and (j < LN)

            n1 = n1_2
            c2 -= 1
            if cl:
                c2 = c2 % LN
            j = 0
            Cond = True if 0 < c2 < LN else False
            while Cond:
                j += 1
                next_face = Faces[G[(c2) % NF]]
                n2 = Normals[c2]
                p2 = V[next_face[0]]

                CC = False
                det = n1[1] * n2[0] - n2[1] * n1[0]
                if abs(det) > 0:
                    t2 = (n1[0] * (p2[1] - p1[1]) - n1[1] * (p2[0] - p1[0])) / det
                    if t2 > 0:
                        h0_ = H0[c2]
                        distVec = [n2[0] * t2, n2[1] * t2]
                        dist = (distVec[0] ** 2 + distVec[1] ** 2) ** (1 / 2)
                        if dist / K < h0_:
                            h0_ = dist / K
                            CC = True
                        H0[c2] = h0_
                c2 -= 1
                if cl:
                    c2 = c2 % LN
                Cond = (True if CC else False) and (True if 0 < c2 < LN else False) and (j < LN)

        for l in range(N):
            h = H0[0]
            face = Faces[G[0]]
            norm_avg = Normals[0]
            p0_ind = face[0]

            p0 = V[p0_ind]
            p1 = [p0[0] + h * norm_avg[0], p0[1] + h * norm_avg[1]]
            p1_ind = len(V)
            V.append(p1)
            new_face1 = [p0_ind, p1_ind]
            p_last = p1_ind
            Faces.append(new_face1)
            last_face = len(Faces) - 1
            first_face = last_face
            p_first = p_last
            H0[0] = H0[0] * k
            if not (cl):
                # NeighbourCells.append([-10,len(cells)+NF if l<N-1 else -10,len(cells)+1,len(cells)-NF if l>0 else -10])
                cell_from_face.append([len(Cells), len(Cells)])
                Sides[len(Sides) - 2].append(last_face)
            else:
                # NeighbourCells.append([len(cells)+NF-1,len(cells)+NF if l<N-1 else -10,len(cells)+1,len(cells)-NF if l>0 else -10])
                cell_from_face.append([len(Cells) + NF - 1, len(Cells)])
            for i in range(0, NF):
                if i < NF - 1 or not (cl):
                    h = H0[i + 1]
                    face = Faces[G[i]]
                    norm_avg = Normals[i + 1]

                    p0_ind = face[1]
                    p0 = V[p0_ind]
                    p1 = [p0[0] + h * norm_avg[0], p0[1] + h * norm_avg[1]]
                    p1_ind = len(V)
                    V.append(p1)
                    new_face1 = [p0_ind, p1_ind]
                    new_face2 = [p_last, p1_ind]
                    cell_from_face[-1]
                    Faces.append(new_face1)
                    if i == NF - 1:
                        cell_from_face.append([len(Cells), len(Cells)])
                    else:
                        cell_from_face.append([len(Cells), len(Cells) + 1])
                    new_G[i] = len(Faces)
                    Faces.append(new_face2)
                    if l == N - 1:
                        cell_from_face.append([len(Cells), len(Cells)])
                    else:
                        cell_from_face.append([len(Cells), len(Cells) + NF])
                    if i == 0:
                        if cl:
                            NeighbourCells.append(
                                [len(Cells) + NF - 1, len(Cells) + NF if l < N - 1 else -10, len(Cells) + 1,
                                 len(Cells) - NF if l > 0 else -10])
                        else:
                            NeighbourCells.append([-10, len(Cells) + NF if l < N - 1 else -10, len(Cells) + 1,
                                                   len(Cells) - NF if l > 0 else -10])
                    elif i == NF - 1:
                        NeighbourCells.append([len(Cells) - 1, len(Cells) + NF if l < N - 1 else -10, -10,
                                               len(Cells) - NF if l > 0 else -10])
                    else:
                        NeighbourCells.append([len(Cells) - 1, len(Cells) + NF if l < N - 1 else -10, len(Cells) + 1,
                                               len(Cells) - NF if l > 0 else -10])
                    Cells.append([face[0], p_last, p1_ind, p0_ind])
                    p_last = p1_ind

                    face_from_cell.append([last_face, len(Faces) - 1, len(Faces) - 2, G[i]])
                    last_face = len(Faces) - 2
                    H0[i + 1] = H0[i + 1] * k
                    if i == NF - 1:
                        Sides[-1].append(last_face)
                else:
                    new_face = [p_last, p_first]
                    Faces.append(new_face)
                    cell_from_face.append([len(Cells), len(Cells) + NF])
                    new_G[i] = len(Faces) - 1
                    NeighbourCells.append([len(Cells) - 1, len(Cells) + NF if l < N - 1 else -10, len(Cells) - NF + 1,
                                           len(Cells) - NF if l > 0 else -10])
                    Cells.append([Faces[G[i]][0], p_last, p_first, Faces[first_face][0]])
                    face_from_cell.append([last_face, len(Faces) - 1, first_face, G[i]])

            G = new_G.copy()

        NewBoundFacesGroup.extend(G)
        if not (cl):
            NewBoundFacesGroup.extend(Sides[-1])
            NewBoundFacesGroup.extend(Sides[len(Sides) - 2])
    return V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroup, Sides


def AutoMergeBL(V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, BoundFacesGroups, Sides, tol):
    # print(Sides)
    # print(face_from_cell)
    # print(cell_from_face)
    # print(boundary_faces_groups)
    # print(Sides)
    if len(Sides) > 1:
        MergeS = []
        for s1 in range(len(Sides) - 1):
            for s2 in range(s1 + 1, len(Sides)):
                fi = Faces[Sides[s1][0]]
                fj = Faces[Sides[s2][0]]
                if fi[0] == fj[0]:
                    MergeS.append([s1, s2])
        MergeP = []
        MergeF = []
        for i in range(len(MergeS)):
            s1, s2 = MergeS[i]
            side1, side2 = Sides[s1], Sides[s2]
            ML = min(len(side1), len(side2))
            for j in range(1, ML):
                f1 = Faces[side1[j]]
                p1_ind = f1[0]
                p1 = V[p1_ind]
                f2 = Faces[side2[j]]
                p2_ind = f2[0]
                p2 = V[p2_ind]

                dist = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2)
                if dist <= tol:
                    MergeP.append([min(p1_ind, p2_ind), max(p1_ind, p2_ind)])
                    MergeF.append([min(side1[j - 1], side2[j - 1]), max(side1[j - 1], side2[j - 1])])

                if j == ML - 1:
                    p1_ind = f1[1]
                    p1 = V[p1_ind]
                    p2_ind = f2[1]
                    p2 = V[p2_ind]

                    dist = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2)
                    if dist <= tol:
                        MergeP.append([min(p1_ind, p2_ind), max(p1_ind, p2_ind)])
                        MergeF.append([min(side1[j], side2[j]), max(side1[j], side2[j])])
        MergeP = np.array(MergeP, np.int32)
        MergeF = np.array(MergeF, np.int32)
        if len(MergeP) > 0:
            Cells = np.array(Cells)
            Faces = np.array(Faces)
            V = np.array(V)
            for i in range(len(BoundFacesGroups)):
                BoundFacesGroups[i] = np.array(BoundFacesGroups[i], np.int32)
            for i in range(len(MergeP)):
                V[MergeP[i][0]] = (V[MergeP[i][0]] + V[MergeP[i][1]]) / 2
            # print(MergeP)
            # print(MergeF)
            # print(len(V),faces)
            DelP = MergeP[::, 1]
            MP = MergeP[::, 0]
            DelF = MergeF[::, 1]
            MF = MergeF[::, 0]
            DelFromBF = MergeF.ravel()
            for i in range(len(Cells)):
                for j in range(len(Cells[i])):
                    idx = find_index(DelP, Cells[i][j])
                    if idx >= 0:
                        Cells[i][j] = MergeP[idx][0]

            for i in range(len(Faces)):
                for j in range(2):
                    idx = find_index(DelP, Faces[i][j])
                    if idx >= 0:
                        Faces[i][j] = MergeP[idx][0]

            for i in range(len(DelP) - 1):
                for j in range(0, len(DelP) - i - 1):
                    if DelP[j] > DelP[j + 1]:
                        DelP[j], DelP[j + 1] = DelP[j + 1], DelP[j]
                        MP[j], MP[j + 1] = MP[j + 1], MP[j]
            for i in range(len(DelF) - 1):
                for j in range(0, len(DelF) - i - 1):
                    if DelF[j] > DelF[j + 1]:
                        DelF[j], DelF[j + 1] = DelF[j + 1], DelF[j]
                        MF[j], MF[j + 1] = MF[j + 1], MF[j]
            # DelP=np.sort(DelP)
            # DelF=np.sort(DelF)

            for i in range(len(MF)):
                f = MF[i]
                df = DelF[i]
                cell = cell_from_face[f][0]
                dcell = cell_from_face[df][0]
                find = face_from_cell[cell].index(f)
                dfind = face_from_cell[dcell].index(df)
                NeighbourCells[cell][find] = dcell
                NeighbourCells[dcell][dfind] = cell
            for i in range(len(MF)):
                f = MF[i]
                df = DelF[i]
                cell_from_face[f][0] = cell_from_face[df][0]

            SSface_from_cell = numba_searchsorted2D(DelF, np.array(face_from_cell))
            # print("1",face_from_cell)
            # print("DelP",DelP)
            # print("MP",MP)
            for i in range(len(face_from_cell)):
                # tmp1=face_from_cell[i].copy()
                for j in range(len(face_from_cell[i])):
                    idx = find_index(DelF, face_from_cell[i][j])
                    if idx >= 0:
                        face_from_cell[i][j] = MF[idx]
                    else:
                        face_from_cell[i][j] -= SSface_from_cell[i][j]
            #     if len(face_from_cell[i])!=len(np.unique(face_from_cell[i])):
            #         print(tmp1,face_from_cell[i],idx)
            # print("2",face_from_cell)
            # print(DelP,DelF)
            # NeighbourCells=numba_delete(NeighbourCells,DelCells)
            # face_from_cell=numba_delete(face_from_cell,DelCells)
            Faces = numba_delete(Faces, DelF)
            cell_from_face = numba_delete(np.array(cell_from_face), DelF).tolist()

            # cell_from_face=numba_delete(cell_from_face,DelFaces)
            V = numba_delete(V, DelP)

            # BoundCells-=numba_searchsorted(DelCells,BoundCells)
            # boundary_faces-=numba_searchsorted(DelFaces,boundary_faces)
            # BoundNodes-=numba_searchsorted(DelNodes,BoundNodes)

            # NeighbourCells-=numba_searchsorted2D(DelCells,NeighbourCells)
            # cell_from_face-=numba_searchsorted2D(DelCells,cell_from_face)
            # face_from_cell-=numba_searchsorted2D(DelFaces,face_from_cell)
            Cells -= numba_searchsorted2D(DelP, Cells)
            Faces -= numba_searchsorted2D(DelP, Faces)
            # print(DelFromBF)
            for i in range(len(BoundFacesGroups)):
                delBF = []
                for j in range(len(BoundFacesGroups[i])):
                    if BoundFacesGroups[i][j] in DelFromBF:
                        delBF.append(j)
                # print(delBF)
                BoundFacesGroups[i] = numba_delete(BoundFacesGroups[i], np.array(delBF, np.int32))
            for i in range(len(BoundFacesGroups)):
                BoundFacesGroups[i] -= numba_searchsorted(DelF, BoundFacesGroups[i])
            V, Faces, Cells = V.tolist(), Faces.tolist(), Cells.tolist()
            for i in range(len(BoundFacesGroups)):
                BoundFacesGroups[i] = BoundFacesGroups[i].tolist()
            # print(len(V),faces)
    # print(boundary_faces_groups)
    RawBoundFacesGroups = copy.deepcopy(BoundFacesGroups)
    for i in range(len(BoundFacesGroups)):
        for j in range(len(BoundFacesGroups[i])):
            RawBoundFacesGroups[i][j] = Faces[BoundFacesGroups[i][j]]
    return V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, BoundFacesGroups, RawBoundFacesGroups


def AddOtherBfaces(Faces, cell_from_face, NewBoundFacesGroups, BoundFacesGroups, ids):
    NewBoundFacesGroups1 = []
    for i in range(len(BoundFacesGroups)):
        if not (i in ids):
            BoundFacesGroups1 = []
            for j in range(len(BoundFacesGroups[i])):
                p1, p2 = BoundFacesGroups[i][j]
                Faces.append([p1, p2])
                cell_from_face.append([-10, -10])
                BoundFacesGroups1.append(len(Faces) - 1)
                # for k in range(len(faces)):
                #     if (faces[k][0]==p1 and faces[k][1]==p2) or (faces[k][1]==p1 and faces[k][0]==p2):
                #         BoundFacesGroups1.append(k)
            NewBoundFacesGroups1.append(BoundFacesGroups1)
        else:
            NewBoundFacesGroups1.append(NewBoundFacesGroups[ids.index(i)])
    return Faces, cell_from_face, NewBoundFacesGroups1


def MergeMeshAndBLMesh(RD, RDBL, BoundFacesGroups, ids):
    MergeF = [[], []]
    MergeP = [[], []]
    # print(RD["boundary_faces_groups"])
    # print(RDBL["boundary_faces_groups"])
    PointsIds = []
    PointsIdsBL = []
    for i in range(len(RD["boundary_faces_groups"])):
        for j in range(len(RD["boundary_faces_groups"][i])):
            f = RD["boundary_faces_groups"][i][j]
            for k in range(2):
                if not (RD["faces"][f][k] in PointsIds):
                    PointsIds.append(RD["faces"][f][k])
        for j in range(len(RDBL["boundary_faces_groups"][i])):
            f = RDBL["boundary_faces_groups"][i][j]
            for k in range(2):
                if not (RDBL["faces"][f][k] in PointsIdsBL):
                    PointsIdsBL.append(RDBL["faces"][f][k])

        # print(PointsIds)
        # print(PointsIdsBL)
    for j in range(len(PointsIds)):
        # print(PointsIdsBL)
        # print(np.sum((RDBL["nodes"][PointsIdsBL]-RD["nodes"][PointsIds[j]])**2,axis=1))
        id = np.argmin(np.sum((RDBL["nodes"][PointsIdsBL] - RD["nodes"][PointsIds[j]]) ** 2, axis=1))
        # print(id)
        MergeP[0].append(PointsIds[j])
        MergeP[1].append(PointsIdsBL[id])
    for i in range(len(RD["boundary_faces_groups"])):
        for j in range(len(RD["boundary_faces_groups"][i])):
            f = RD["boundary_faces_groups"][i][j]
            p1, p2 = RD["faces"][f]
            ind1, ind2 = MergeP[0].index(p1), MergeP[0].index(p2)
            p1_bl, p2_bl = MergeP[1][ind1], MergeP[1][ind2]
            for k in range(len(RDBL["boundary_faces_groups"][i])):
                f_bl = RDBL["boundary_faces_groups"][i][j]
                if (RDBL["faces"][f_bl][0] == p1_bl and RDBL["faces"][f_bl][1] == p2_bl) or (
                        RDBL["faces"][f_bl][1] == p1_bl and RDBL["faces"][f_bl][0] == p2_bl):
                    MergeF[0].append(f)
                    MergeF[1].append(f_bl)
                    break
    MergeP = np.array(MergeP)
    for i in range(len(MergeP[1]) - 1):
        for j in range(0, len(MergeP[1]) - i - 1):
            if MergeP[1][j] > MergeP[1][j + 1]:
                MergeP[1][j], MergeP[1][j + 1] = MergeP[1][j + 1], MergeP[1][j]
                MergeP[0][j], MergeP[0][j + 1] = MergeP[0][j + 1], MergeP[0][j]
    MergeF = np.array(MergeF)
    for i in range(len(MergeF[1]) - 1):
        for j in range(0, len(MergeF[1]) - i - 1):
            if MergeF[1][j] > MergeF[1][j + 1]:
                MergeF[1][j], MergeF[1][j + 1] = MergeF[1][j + 1], MergeF[1][j]
                MergeF[0][j], MergeF[0][j + 1] = MergeF[0][j + 1], MergeF[0][j]

    LN = len(RD["nodes"])
    LF = len(RD["faces"])
    LC = len(RD["cells"])

    NewBoundFacesGroups = []
    for i in range(len(RDBL["boundary_faces_groups"])):
        if i in ids:
            NewBoundFacesGroup = []
            for j in range(len(BoundFacesGroups[i])):
                p1_, p2_ = BoundFacesGroups[i][j]
                for k in range(len(RDBL["faces"])):
                    p1, p2 = RDBL["faces"][k]
                    if (p1_ == p1 and p2_ == p2) or (p1_ == p2 and p2_ == p1):
                        NewBoundFacesGroup.append(k)
                        break
            NewBoundFacesGroups.append(NewBoundFacesGroup)
        else:
            NewBoundFacesGroups.append(RDBL["boundary_faces_groups"][i])
    RDBL["boundary_faces_groups"] = NewBoundFacesGroups
    for i in range(len(RDBL["boundary_faces_groups"])):
        SSBoundFacesGroup = numba_searchsorted(MergeF[1], np.array(RDBL["boundary_faces_groups"][i], np.int32))
        for j in range(len(RDBL["boundary_faces_groups"][i])):
            if RDBL["boundary_faces_groups"][i][j] in MergeF[1]:
                RDBL["boundary_faces_groups"][i][j] = MergeF[0][find_index(MergeF[1], RDBL["boundary_faces_groups"][i][j])]
            else:
                RDBL["boundary_faces_groups"][i][j] += -SSBoundFacesGroup[j] + LF
    RD["boundary_faces_groups"] = RDBL["boundary_faces_groups"]
    for i in range(len(RD["boundary_faces_groups"])):
        RD["boundary_faces_groups"][i] = np.array(RD["boundary_faces_groups"][i], np.int32)

    RDBL["nodes"] = numba_delete(RDBL["nodes"], MergeP[1])
    RD["nodes"] = np.append(RD["nodes"], RDBL["nodes"], axis=0)

    for i in range(len(RDBL["NeighbourCells"])):
        for j in range(4):
            if RDBL["NeighbourCells"][i][j] != -10:
                RDBL["NeighbourCells"][i][j] += LC
    for i in range(len(MergeF[1])):
        f = MergeF[0][i]
        df = MergeF[1][i]
        cell = RD["cell_from_face"][f][0]
        dcell = RDBL["cell_from_face"][df][0]
        if dcell != -10:
            find = find_index(RD["face_from_cell"][cell], f)
            dfind = find_index(RDBL["face_from_cell"][dcell], df)
            if dfind == -100:
                print(df, dcell, RDBL["face_from_cell"][dcell], RDBL["cell_from_face"][df], RDBL["cell_from_face"])
            RDBL["NeighbourCells"][dcell][dfind] = cell
            RD["NeighbourCells"][cell][find] = dcell + LC  ###
    NeighbourCellsNew = np.zeros((len(RD["NeighbourCells"]), 4), np.int32)
    for i in range(len(RD["NeighbourCells"])):
        NeighbourCellsNew[i][0] = RD["NeighbourCells"][i][0]
        NeighbourCellsNew[i][1] = RD["NeighbourCells"][i][1]
        NeighbourCellsNew[i][2] = RD["NeighbourCells"][i][2]
        NeighbourCellsNew[i][3] = -10
    RD["NeighbourCells"] = np.append(NeighbourCellsNew, RDBL["NeighbourCells"], axis=0)

    SSface_from_cell = numba_searchsorted2D(MergeF[1], RDBL["face_from_cell"])
    for i in range(len(RDBL["face_from_cell"])):
        for j in range(len(RDBL["face_from_cell"][i])):
            f_bl = RDBL["face_from_cell"][i][j]
            if f_bl in MergeF[1]:
                f = MergeF[0][find_index(MergeF[1], f_bl)]
                RDBL["face_from_cell"][i][j] = f
            else:
                RDBL["face_from_cell"][i][j] += -SSface_from_cell[i][j] + LF
    face_from_cellNew = np.zeros((len(RD["face_from_cell"]), 4), np.int32)
    for i in range(len(RD["face_from_cell"])):
        face_from_cellNew[i][0] = RD["face_from_cell"][i][0]
        face_from_cellNew[i][1] = RD["face_from_cell"][i][1]
        face_from_cellNew[i][2] = RD["face_from_cell"][i][2]
        face_from_cellNew[i][3] = -10
    RD["face_from_cell"] = np.append(face_from_cellNew, RDBL["face_from_cell"], axis=0)

    for i in range(len(MergeF[0])):
        f = MergeF[0][i]
        f_bl = MergeF[1][i]
        cell_bl = RDBL["cell_from_face"][f_bl][0]
        if cell_bl != -10:
            RD["cell_from_face"][f][1] = cell_bl + LC
    RDBL["cell_from_face"] = numba_delete(RDBL["cell_from_face"], MergeF[1])
    RDBL["cell_from_face"] += LC
    RD["cell_from_face"] = np.append(RD["cell_from_face"], RDBL["cell_from_face"], axis=0)

    RDBL["faces"] = numba_delete(RDBL["faces"], MergeF[1])
    SSFaces = numba_searchsorted2D(MergeP[1], RDBL["faces"])
    for i in range(len(RDBL["faces"])):
        for j in range(len(RDBL["faces"][i])):
            if RDBL["faces"][i][j] in MergeP[1]:
                RDBL["faces"][i][j] = MergeP[0][find_index(MergeP[1], RDBL["faces"][i][j])]
            else:
                RDBL["faces"][i][j] += -SSFaces[i][j] + LN
    RD["faces"] = np.append(RD["faces"], RDBL["faces"], axis=0)

    SSCells = numba_searchsorted2D(MergeP[1], RDBL["cells"])
    for i in range(len(RDBL["cells"])):
        for j in range(len(RDBL["cells"][i])):
            if RDBL["cells"][i][j] in MergeP[1]:
                RDBL["cells"][i][j] = MergeP[0][find_index(MergeP[1], RDBL["cells"][i][j])]
            else:
                RDBL["cells"][i][j] += -SSCells[i][j] + LN

    CellsNew = np.zeros((len(RD["cells"]), 4), np.int32)
    for i in range(len(RD["cells"])):
        CellsNew[i][0] = RD["cells"][i][0]
        CellsNew[i][1] = RD["cells"][i][1]
        CellsNew[i][2] = RD["cells"][i][2]
        CellsNew[i][3] = -10
    RD["cells"] = np.append(CellsNew, RDBL["cells"], axis=0)

    nface_of_cell = np.ones((len(RD["cells"])), dtype=np.int32) * 3
    nface_of_cell[LC:] = np.ones((len(RDBL["cells"])), dtype=np.int32) * 4
    RD["nface_of_cell"] = nface_of_cell
    # boundary_face_from_face,boundary_cell_from_cell,boundary_faces,BoundCells
    CellCentre = np.zeros((len(RD["cells"]), 2), np.float64)
    for i in range(len(RD["cells"])):
        for j in range(nface_of_cell[i]):
            CellCentre[i] += RD["nodes"][RD["cells"][i][j]]
        CellCentre[i] /= nface_of_cell[i]
    RD["CellCentre"] = CellCentre

    Normals = np.ones((len(RD["faces"]), 2), np.float64)
    for i in range(len(RD["faces"])):
        Normals[i] = [RD["nodes"][RD["faces"][i][1]][1] - RD["nodes"][RD["faces"][i][0]][1],
                      RD["nodes"][RD["faces"][i][0]][0] - RD["nodes"][RD["faces"][i][1]][0]]
        Normals[i] = Normals[i] / np.sum(Normals[i] ** 2) ** (1 / 2)
        v = RD["CellCentre"][RD["cell_from_face"][i][1]] - (
                    RD["nodes"][RD["faces"][i][0]] + RD["nodes"][RD["faces"][i][1]]) / 2
        if v[0] * Normals[i][0] + v[1] * Normals[i][1] < 0:
            Normals[i] = -Normals[i]

    Normals_sign = np.ones((len(RD["cells"]), 4), dtype=np.int32)
    for i in range(len(RD["cells"])):
        for j in range(nface_of_cell[i]):
            if RD["cell_from_face"][RD["face_from_cell"][i][j]][1] == i:  # norm in
                Normals_sign[i][j] = -1
    RD["normals"] = Normals
    RD["normals_signs"] = Normals_sign

    Faces_Areas = Find_Faces_Areas(RD["faces"], RD["nodes"], RD["normals"])
    Cells_Volumes = Find_Cells_Volumes_nf(RD["cells"], RD["nodes"], RD["nface_of_cell"])
    RD["Faces_Areas"] = Faces_Areas
    RD["Cells_Volumes"] = Cells_Volumes
    face_from_node, cell_from_node = NodeConnectivity_nf(RD["nodes"], RD["faces"], RD["cells"], RD["nface_of_cell"])
    RD["face_from_node"], RD["cell_from_node"] = face_from_node, cell_from_node

    BoundFaces = np.array(RD["boundary_faces_groups"][0], np.int32)
    for i in range(1, len(RD["boundary_faces_groups"])):
        BoundFaces = np.append(BoundFaces, RD["boundary_faces_groups"][i])
    RD["boundary_faces"] = BoundFaces

    BFace_from_face = np.ones((len(RD["faces"])), dtype=np.int32) * (-1)
    tmp = np.zeros((len(BoundFaces)), np.int32)
    for i in range(len(tmp)):
        tmp[i] = i
    BFace_from_face[BoundFaces] = tmp
    RD["boundary_face_from_face"] = BFace_from_face

    BoundCells = []
    for i in range(len(BoundFaces)):
        f = BoundFaces[i]
        cell = RD["cell_from_face"][f][0]
        BoundCells.append(cell)
    BoundCells = np.unique(BoundCells)
    RD["BoundCells"] = BoundCells

    BCell_from_cell = np.ones((len(RD["cells"])), dtype=np.int32) * (-1)
    tmp = np.zeros((len(BoundCells)), np.int32)
    for i in prange(len(tmp)):
        tmp[i] = i
    BCell_from_cell[BoundCells] = tmp
    RD["boundary_cell_from_cell"] = BCell_from_cell

    RD["is_mixed_mesh"] = True
    return RD


def NodeConnectivity_nf(Nodes, Faces, Cells, nface_of_cell):
    face_from_node = []
    for i in range(len(Nodes)):
        face_from_node.append([])
    for i in range(len(Faces)):
        face_from_node[Faces[i][0]].append(i)
        face_from_node[Faces[i][1]].append(i)
    cell_from_node = []
    for i in range(len(Nodes)):
        cell_from_node.append([])
    for i in range(len(Cells)):
        for j in range(nface_of_cell[i]):
            cell_from_node[Cells[i][j]].append(i)
    return face_from_node, cell_from_node


@numba.njit
def Find_Faces_Areas(Faces, Nodes, Normals):
    Faces_Areas = np.zeros((len(Faces)), np.float64)
    for i in range(len(Faces)):
        Faces_Areas[i] = np.sum((Nodes[Faces[i][0]] - Nodes[Faces[i][1]]) ** 2) ** (1 / 2)
    return Faces_Areas


@numba.njit
def Find_Cells_Volumes_nf(Cells, Nodes, nface_of_cell):
    Cells_Volumes = np.zeros((len(Cells)), np.float64)
    for i in range(len(Cells)):
        if nface_of_cell[i] == 3:
            v1 = Nodes[Cells[i][0]] - Nodes[Cells[i][1]]
            v2 = Nodes[Cells[i][2]] - Nodes[Cells[i][1]]
            Cells_Volumes[i] = (v2[0] * v1[1] - v1[0] * v2[1]) / 2
        elif nface_of_cell[i] == 4:
            v1 = Nodes[Cells[i][0]] - Nodes[Cells[i][1]]
            v2 = Nodes[Cells[i][2]] - Nodes[Cells[i][1]]
            Cells_Volumes[i] = abs((v2[0] * v1[1] - v1[0] * v2[1]) / 2)
            v1 = Nodes[Cells[i][0]] - Nodes[Cells[i][3]]
            v2 = Nodes[Cells[i][2]] - Nodes[Cells[i][3]]
            Cells_Volumes[i] += abs((v2[0] * v1[1] - v1[0] * v2[1]) / 2)
    return Cells_Volumes


def PointsEquality(p1, p2):
    if ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2) < 0.0000001:
        return True
    else:
        return False


def ParametricBound(f, V, BoundFacesGroups, N, tmin, tmax, closed=True, discr=20000, NB=True):
    if NB:
        BoundFacesGroups.append([])
    discr = max(discr, 10 * N)
    S = 0
    dt = (tmax - tmin) / discr
    NF = False
    TS = np.append(np.arange(tmin, tmax, dt), tmax)
    p0 = f(tmin)
    p = f(tmin + dt)
    ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
    dir0 = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
    disc_p = [[0, p0, tmin]]
    max_ds = 0
    BL = 4
    for t in TS[1:]:
        p = f(t)
        ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
        if ds > max_ds:
            max_ds = ds
        S += ds
        dir = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
        C = max(min(dir[0] * dir0[0] + dir[1] * dir0[1], 1), -1)
        if np.arccos(C) >= np.pi / 20 and BL < 1:
            BL = 4
            disc_p.append([S - ds / 2, [(p[0] + p0[0]) / 2, (p[1] + p0[1]) / 2], t - dt / 2])
        BL -= 1
        dir0 = dir
        p0 = p
    disc_p.append([S, f(tmax), tmax])
    if S / max_ds < 10 * N:
        dt = dt * S / max_ds / (10 * N)
    Ns = []
    Ls = []
    for i in range(len(disc_p) - 1):
        Li = disc_p[i + 1][0] - disc_p[i][0]
        Ni = max(0, round(Li / S * (N - 1) - 1))
        Ns.append(Ni)
        Ls.append(Li / (Ni + 1))
    t = tmin
    i = 0
    p0 = f(tmin)
    S1 = 0
    lenV = len(V)
    V.append(disc_p[0][1])
    j = 0
    while i < len(Ns):
        if Ns[i] != 0 and j < Ns[i]:
            t += dt
            if t >= tmax:
                break
            p = f(t)
            ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
            S1 += ds
            if S1 >= Ls[i]:
                V.append(p)
                BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
                j += 1
                S1 = S1 - Ls[i]
            p0 = p
        else:
            V.append(disc_p[i + 1][1])
            BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
            i += 1
            S1 = 0
            t = disc_p[i][2]
            p0 = f(t)
            j = 0
    if closed:
        BoundFacesGroups[-1].append([len(V) - 1, lenV])
    return BoundFacesGroups, V


def ParametricBoundCurv(f, V, BoundFacesGroups, N, tmin, tmax, closed=True, discr=20000, NB=True, CurvMinSize=-1,
                        CurvMinAngle=-1):
    if NB:
        BoundFacesGroups.append([])
    discr = max(discr, 10 * N)
    S = 0
    dt = (tmax - tmin) / discr
    NF = False
    TS = np.append(np.arange(tmin, tmax, dt), tmax)
    p0 = f(tmin)
    p = f(tmin + dt)
    ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
    dir0 = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
    disc_p = [[0, p0, tmin]]
    max_ds = 0
    BL = 4
    Der1 = []
    for t in TS[1:]:
        p = f(t)
        ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
        if ds > max_ds:
            max_ds = ds
        S += ds
        dir = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
        C = max(min(dir[0] * dir0[0] + dir[1] * dir0[1], 1), -1)
        if np.arccos(C) >= np.pi / 20 and BL < 1:
            BL = 4
            disc_p.append([S - ds / 2, [(p[0] + p0[0]) / 2, (p[1] + p0[1]) / 2], t - dt / 2])
        BL -= 1
        Der1.append(dir)
        dir0 = dir
        p0 = p
    Der1.insert(0, [Der1[0][0] - (Der1[1][0] - Der1[0][0]), Der1[0][1] - (Der1[1][1] - Der1[0][1])])
    Der1.append([Der1[-1][0] - (Der1[-2][0] - Der1[-1][0]), Der1[-1][1] - (Der1[-2][1] - Der1[-1][1])])
    p0 = f(tmin)
    KS = []  # =dAngle
    i = 0
    for t in TS[1:]:
        i += 1
        p = f(t)
        ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
        Der2 = [(-Der1[i - 1][0] + Der1[i][0]), (-Der1[i - 1][1] + Der1[i][1])]
        ks = abs(Der2[0] * Der1[i][1] - Der2[1] * Der1[i][0]) / (Der1[i][0] ** 2 + Der1[i][1] ** 2) ** (3 / 2)
        KS.append(ks)
        # KS.append(((-Der1[i-1][0]+Der1[i][0])**2+(-Der1[i-1][1]+Der1[i][1])**2)**(1/2))
        p0 = p
    KS.insert(0, KS[0])
    KS_np = np.array(KS)
    for i in range(2, len(KS_np) - 2):
        if (KS_np[i - 1] + KS_np[i] + KS_np[i + 1]) / 3 > 100 * (KS_np[i + 2] + KS_np[i - 2]) / 2:
            KS_np[i - 1], KS_np[i], KS_np[i + 1] = (KS_np[i - 2] * 2 + KS_np[i + 2]) / 3, (
                        KS_np[i + 2] + KS_np[i - 2]) / 2, (KS_np[i - 2] + 2 * KS_np[i + 2]) / 3
    TS_np = np.array(TS)
    print(KS_np[:300])
    print(np.argmax(KS_np), KS_np[np.argmax(KS_np) - 20:np.argmax(KS_np) + 20])
    print(TS_np[np.argmax(KS_np) - 20:np.argmax(KS_np) + 20])
    print(disc_p)
    disc_p.append([S, f(tmax), tmax])
    # if cell_areas/max_ds<10*N:
    #     dt=dt*cell_areas/max_ds/(10*N)
    Ns = []
    Ls = []
    for i in range(len(disc_p) - 1):
        Li = disc_p[i + 1][0] - disc_p[i][0]
        Ni = max(0, round(Li / S * (N - 1) - 1))
        Ns.append(Ni)
        Ls.append(Li / (Ni + 1))
    t = tmin
    i = 0
    p0 = f(tmin)
    S1 = 0
    lenV = len(V)
    V.append(disc_p[0][1])
    j = 0
    k = 0
    Dang = 0
    if CurvMinAngle == -1:
        CurvMinAngle = 1000
    else:
        CurvMinAngle = CurvMinAngle / 180 * np.pi
    if CurvMinSize == -1:
        CurvMinSize = 10e10
    # print(disc_p)
    while i < len(Ns):
        # if Ns[i]!=0 and j<Ns[i]:
        if t <= disc_p[i + 1][2] - dt:
            t += dt
            if k > 3 or i == 0 or i == len(Ns) - 1:
                Dang += np.interp(t, TS_np, KS_np)
            if t >= tmax:
                break
            p = f(t)
            ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
            S1 += ds
            if S1 >= Ls[i] or (Dang >= CurvMinAngle and S1 >= CurvMinSize):
                V.append(p)
                BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
                j += 1
                S1 = 0
                Dang = 0
            p0 = p
            k += 1
        else:
            # print(i,disc_p[i+1][1])
            V.append(disc_p[i + 1][1])
            BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
            i += 1
            k = 0
            S1 = 0
            Dang = 0
            t = disc_p[i][2]
            p0 = f(t)
            j = 0
    if closed:
        BoundFacesGroups[-1].append([len(V) - 1, lenV])
    return BoundFacesGroups, V


def CompDS(t0, t1, f):
    p0 = f(t0)
    p = f(t1)
    ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
    return ds


def findDT(t, dt, ds_target, f, tmax):
    k = 0.1
    while abs(CompDS(t, t + dt, f) - ds_target) / ds_target > 0.05:
        if t + dt * (1 + k) > tmax:
            dt = tmax - t
            break
        dt_n = dt - (CompDS(t, t + dt, f) - ds_target) / (
                    (CompDS(t, t + dt * (1 + k), f) - CompDS(t, t + dt * (1 - k), f)) / (2 * k * dt))
        if dt * dt_n > 0:
            dt = dt_n
        else:
            dt = dt / 10
    return dt


def ParametricBoundCurv_New(f, V, BoundFacesGroups, N, tmin, tmax, closed=True, discr=20000, NB=True, CurvMinSize=-1,
                            CurvMinAngle=-1):
    if NB:
        BoundFacesGroups.append([])
    if CurvMinAngle == -1:
        CurvMinAngle = 1000
    else:
        CurvMinAngle = CurvMinAngle / 180 * np.pi
    if CurvMinSize == -1:
        CurvMinSize = 10e10

    S = 0
    dt = (tmax - tmin) / discr
    TS = np.append(np.arange(tmin, tmax, dt), tmax)
    p0 = f(tmin)
    for t in TS[1:]:
        p = f(t)
        ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
        S += ds
        p0 = p

    target_ds = min(CurvMinSize, S / (N * (500 // N) if N < 500 else N)) / 10
    dt_def = dt
    t = tmin
    s = 0
    p0 = f(tmin)
    TS = [tmin]
    SS = [0]
    PS = [p0]
    print("Before 1 while", S / target_ds)
    tmp = 0
    while t < tmax:
        # if tmp>1000:
        #     break
        # if tmp%1==0:
        #     print(tmp,t,tmin,tmax,cell_areas,dt)
        # tmp+=1
        if t + dt * 1.2 < tmax:
            dt = findDT(t, dt, target_ds, f, tmax)
            t_new = t + dt
        else:
            dt = tmax - t
            t_new = tmax
        ds = CompDS(t, t_new, f)
        s += ds
        t = t_new
        p = f(t)
        TS.append(t)
        SS.append(s)
        PS.append(p)

        # tmp+=1
        # while True:
        #     t_new=t+dt
        #     if t_new>tmax:
        #         dt=tmax-t
        #         t_new=tmax
        #     p=f(t_new)
        #     ds=((p[0]-p0[0])**2+(p[1]-p0[1])**2)**(1/2)
        #     if 4*ds<target_ds and t_new!=tmax:
        #         dt=dt*2
        #     elif ds>target_ds:
        #         dt=dt/2
        #     else:
        #         p0=p
        #         s+=ds
        #         t=t_new
        #         TS.append(t)
        #         SS.append(s)
        #         PS.append(p0)
        #         break

    print("After 1 while", len(SS))
    Der1 = []
    BL = 4
    disc_p = []
    for i in range(1, len(TS)):
        # t=TS[i]
        p = PS[i]
        p0 = PS[i - 1]
        ds = SS[i] - SS[i - 1]
        der = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
        if i > 1 and i < len(TS) - 1:
            C = max(min(der[0] * Der1[-1][0] + der[1] * Der1[-1][1], 1), -1)
            if np.arccos(C) >= np.pi / 20 and BL < 1:
                t1 = TS[i]
                t0 = TS[i - 1]
                print(Der1[-1], der)
                for j in range(30):
                    t = (t0 + t1) / 2
                    # print(i,j,t,f(t),f(t0),f(t1))
                    p_tmp = f(t)
                    p0_tmp = f(t0)
                    ds_tmp = ((p0_tmp[0] - p_tmp[0]) ** 2 + (p0_tmp[1] - p_tmp[1]) ** 2) ** (1 / 2)
                    der1 = [(p_tmp[0] - p0_tmp[0]) / ds_tmp, (p_tmp[1] - p0_tmp[1]) / ds_tmp]
                    # print(Der1[-1],der1)
                    C = max(min(der1[0] * Der1[-1][0] + der1[1] * Der1[-1][1], 1), -1)
                    if np.arccos(C) >= np.pi / 50000:
                        t1 = t
                    else:
                        t0 = t
                BL = 4
                disc_p.append([i, t])
        BL -= 1
        Der1.append(der)
        p0 = p
    Der1.insert(0, [Der1[0][0] - (Der1[1][0] - Der1[0][0]), Der1[0][1] - (Der1[1][1] - Der1[0][1])])
    for i in range(len(disc_p)):
        idx, t = disc_p[i]
        idx = idx + i
        TS.insert(idx, t)
        p = f(t)
        p0 = PS[idx - 1]
        ds = ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** (1 / 2)
        s = SS[idx - 1] + ds
        SS.insert(idx, s)
        der = [(p[0] - p0[0]) / ds, (p[1] - p0[1]) / ds]
        Der1.insert(idx, der)
        PS.insert(idx, p)
        p1 = PS[idx + 1]
        ds1 = SS[idx + 1] - SS[idx]
        Der1[idx + 1] = [(p1[0] - p[0]) / ds1, (p1[1] - p[1]) / ds1]
        disc_p[i] = idx

    disc_p.insert(0, 0)
    disc_p.append(len(SS) - 1)
    # print("disc_p",disc_p)
    # for i in range(len(disc_p)):
    #     j=disc_p[i]
    #     print("--------",j,disc_p[i])
    #     print(SS[j-3:j+3])
    #     print(TS[j-3:j+3])
    #     print(Der1[j-3:j+3])
    #     print(PS[j-3:j+3])
    Der1.append([Der1[-1][0] - (Der1[-2][0] - Der1[-1][0]), Der1[-1][1] - (Der1[-2][1] - Der1[-1][1])])

    KS = []
    for i in range(len(SS)):
        Der2 = [Der1[i + 1][0] - Der1[i][0], Der1[i + 1][1] - Der1[i][1]]
        D1 = [(Der1[i + 1][0] + Der1[i][0]) / 2, (Der1[i + 1][1] + Der1[i][1]) / 2]
        ks = abs(Der2[0] * D1[1] - Der2[1] * D1[0]) / (D1[0] ** 2 + D1[1] ** 2) ** (3 / 2)
        KS.append(ks)
    KS_np = np.array(KS, np.float32)
    for i in range(2, len(KS_np) - 2):
        if (KS_np[i - 1] + KS_np[i] + KS_np[i + 1]) / 3 > 100 * (KS_np[i + 2] + KS_np[i - 2]) / 2:
            KS_np[i - 1], KS_np[i], KS_np[i + 1] = (KS_np[i - 2] * 2 + KS_np[i + 2]) / 3, (
                        KS_np[i + 2] + KS_np[i - 2]) / 2, (KS_np[i - 2] + 2 * KS_np[i + 2]) / 3
    ks = 0
    for i in range(len(SS)):
        ks += KS_np[i]
        KS_np[i] = ks
    SS_np = np.array(SS, np.float32)

    Ls = []
    for i in range(len(disc_p) - 1):
        Li = SS_np[disc_p[i + 1]] - SS_np[disc_p[i]]
        Ni = max(0, round(Li / SS_np[-1] * (N - 1) - 1))
        Ls.append(Li / (Ni + 1))

    i = 0
    j = 0
    lenV = len(V)
    V.append(PS[0])
    Dang = 0

    l = Ls[0]
    sl = 0
    ksl = 0
    # print("SS",len(SS))
    while i < len(SS):
        if i == disc_p[j + 1]:
            p = PS[i]
            V.append(p)
            BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
            ksl = KS_np[i]
            sl = SS_np[i]
            i += 1
            j += 1
            if i != len(SS_np):
                l = Ls[j]
            else:
                break
        s = SS_np[i]
        ds = s - sl
        ks = KS_np[i]
        Dang = abs(ks - ksl)
        if ds >= l or (Dang >= CurvMinAngle and ds >= CurvMinSize):
            if SS_np[disc_p[j + 1]] - s > 0.75 * ds:
                p = PS[i]
                V.append(p)
                BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
                ksl = ks
                sl = s
                i += 1
            else:
                i = disc_p[j + 1]
                p = PS[i]
                V.append(p)
                BoundFacesGroups[-1].append([len(V) - 2, len(V) - 1])
                ksl = KS_np[i]
                sl = SS_np[i]
                i += 1
                j += 1
                if i != len(SS_np):
                    l = Ls[j]
        else:
            i += 1
    if closed:
        BoundFacesGroups[-1].append([len(V) - 1, lenV])
    return BoundFacesGroups, V


def CheckVertexRep(V, tol):
    rep = []
    for i in range(len(V) - 1):
        for j in range(i + 1, len(V)):
            if abs(V[i][0] - V[j][0]) <= tol and abs(V[i][1] - V[j][1]) <= tol:
                rep.append(V[i])
    return rep


def FixVertexRep(V, F, tol):
    rep = []
    for i in range(len(V) - 1):
        for j in range(i + 1, len(V)):
            if abs(V[i][0] - V[j][0]) <= tol and abs(V[i][1] - V[j][1]) <= tol:
                rep.append([i, j])
    i = 0
    while i < len(rep):
        r = False
        for j in range(i + 1, len(rep)):
            if r:
                break
            for k in range(len(rep[j])):
                if rep[j][k] in rep[i]:
                    for l in range(len(rep[j])):
                        if not (rep[j][l] in rep[i]):
                            rep[i].append(rep[j][l])
                    rep.pop(j)
                    r = True
                    break
        if not (r):
            i += 1
    changes = []
    for i in range(len(rep)):
        rep[i] = sorted(rep[i])
        piv = rep[i].pop(0)
        r = rep[i]
        for m in range(len(F)):
            for j in range(len(F[m])):
                for k in [0, 1]:
                    if F[m][j][k] in r:
                        F[m][j][k] = piv
                    else:
                        offset = 0
                        for l in range(len(r)):
                            if F[m][j][k] > r[l]:
                                offset += 1
                        F[m][j][k] -= offset
        for j in range(i + 1, len(rep)):
            for k in range(len(rep[j])):
                offset = 0
                for l in range(len(r)):
                    if rep[j][k] > r[l]:
                        offset += 1
                rep[j][k] -= offset
        for i in r[::-1]:
            V.pop(i)
        for m in range(len(F)):
            j = 0
            while j < len(F[m]):
                if abs(F[m][j][0] - F[m][j][1]) <= tol:
                    F[m].pop(j)
                else:
                    j += 1
    return V, F



def ExportMeshJSON(returnDict, file_name="mesh"):
    Mesh = returnDict.copy()
    for key in Mesh.keys():
        if key == "boundary_faces_groups" or key == "Cell_to_Node_Interpolants":
            Mesh[key] = [Mesh[key][i].tolist() for i in range(len(Mesh[key]))]
        else:
            try:
                Mesh[key] = Mesh[key].tolist()
            except:
                pass
    Mesh["Stats"] = {"N_nodes": len(returnDict["nodes"]), "N_faces": len(returnDict["faces"]),
                     "N_cells": len(returnDict["cells"])}
    with open(f'{file_name}.json', 'w') as file:
        json.dump(Mesh, file)



@numba.njit
def lineseg(l, T, t):
    p1 = l[0]
    p2 = l[1]
    k = (t - T[0]) / (T[1] - T[0])
    x = p1[0] + (p2[0] - p1[0]) * k
    y = p1[1] + (p2[1] - p1[1]) * k
    return x, y


@numba.njit
def arc(c, fi1, fi2, r, T, t):
    fi = fi1 + (fi2 - fi1) * (t - T[0]) / (T[1] - T[0])
    return c[0] + r * np.sin(fi), c[1] + r * np.cos(fi)


def createFuncFromSeg(P, R, NP=True):
    closed = False
    if P[0][0] == P[-1][0] and P[0][0] == P[-1][0]:
        closed = True
    L = []
    for i in range(len(P) - 1):
        p1 = P[i]
        p2 = P[i + 1]
        L.append([p1, p2])
    L = np.array(L, np.float64)
    R = np.array(R, np.float64)
    t_cur = 0
    instr = []
    for i in range(len(L)):
        if i < len(L):
            if i == 0 and closed:
                l1 = L[-1]
                l2 = L[0]
                r = R[-1]
                dl1 = l1[1] - l1[0]
                dl2 = l2[1] - l2[0]
                dl1m = (dl1[0] ** 2 + dl1[1] ** 2) ** (1 / 2)
                dl2m = (dl2[0] ** 2 + dl2[1] ** 2) ** (1 / 2)

                v = dl1[0] * dl2[1] - dl1[1] * dl2[0]
                if v == 0 or r == 0:
                    pass
                else:
                    d1 = np.array([-dl1[1], dl1[0]]) * np.sign(v) * r / dl1m
                    d2 = np.array([-dl2[1], dl2[0]]) * np.sign(v) * r / dl2m
                    d1m = (d1[0] ** 2 + d1[1] ** 2) ** (1 / 2)
                    d2m = (d2[0] ** 2 + d2[1] ** 2) ** (1 / 2)
                    l1_ = l1 + d1
                    l2_ = l2 + d2
                    c = np.zeros(2)
                    c[0] = ((l2_[0][0] * l2_[1][1] - l2_[0][1] * l2_[1][0]) * dl1[0] + (
                                l1_[0][1] * l1_[1][0] - l1_[0][0] * l1_[1][1]) * dl2[0]) / v
                    if abs(dl1[0]) > abs(dl2[0]):
                        c[1] = dl1[1] / dl1[0] * (c[0] - l1_[0][0]) + l1_[0][1]
                    else:
                        c[1] = dl2[1] / dl2[0] * (c[0] - l2_[0][0]) + l2_[0][1]
                    int2 = c - d2
                    l2new = np.array([int2, l2[1]])
                    L[0] = l2new
            l1 = L[i]
            if i == len(L) - 1:
                l2 = L[0]
            else:
                l2 = L[i + 1]
            r = R[i]
            if i == len(L) - 1 and not (closed):
                r = 0
            dl1 = l1[1] - l1[0]
            dl2 = l2[1] - l2[0]
            # print(i,l1[1],l1[0],dl1)
            dl1m = (dl1[0] ** 2 + dl1[1] ** 2) ** (1 / 2)
            dl2m = (dl2[0] ** 2 + dl2[1] ** 2) ** (1 / 2)

            v = dl1[0] * dl2[1] - dl1[1] * dl2[0]
            if v == 0 or r == 0:
                l1_len = ((l1[0][0] - l1[1][0]) ** 2 + (l1[0][1] - l1[1][1]) ** 2) ** (1 / 2)
                T = np.array([t_cur, t_cur + l1_len])
                t_cur = t_cur + l1_len
                instr.append([lineseg, [l1, T]])
            else:
                d1 = np.array([-dl1[1], dl1[0]]) * np.sign(v) * r / dl1m
                d2 = np.array([-dl2[1], dl2[0]]) * np.sign(v) * r / dl2m
                d1m = (d1[0] ** 2 + d1[1] ** 2) ** (1 / 2)
                d2m = (d2[0] ** 2 + d2[1] ** 2) ** (1 / 2)
                l1_ = l1 + d1
                l2_ = l2 + d2
                c = np.zeros(2)
                c[0] = ((l2_[0][0] * l2_[1][1] - l2_[0][1] * l2_[1][0]) * dl1[0] + (
                            l1_[0][1] * l1_[1][0] - l1_[0][0] * l1_[1][1]) * dl2[0]) / v
                if abs(dl1[0]) > abs(dl2[0]):
                    c[1] = dl1[1] / dl1[0] * (c[0] - l1_[0][0]) + l1_[0][1]
                else:
                    c[1] = dl2[1] / dl2[0] * (c[0] - l2_[0][0]) + l2_[0][1]
                int1 = c - d1
                int2 = c - d2
                S1 = -d1[0] / d1m
                C1 = -d1[1] / d1m
                dt = -np.sign(d1[0] * d2[1] - d1[1] * d2[0]) * np.arccos((d1[0] * d2[0] + d1[1] * d2[1]) / d1m / d2m)
                if np.arcsin(S1) >= 0:
                    t1 = np.pi + (np.arccos(C1) - np.pi)
                else:
                    t1 = np.pi - (np.arccos(C1) - np.pi)
                t2 = t1 + dt
                l1new = np.array([l1[0], int1])
                l2new = np.array([int2, l2[1]])
                if i == len(L) - 1:
                    L[0] = l2new
                else:
                    L[i + 1] = l2new
                L[i] = l1new
                l1new_len = ((l1new[0][0] - l1new[1][0]) ** 2 + (l1new[0][1] - l1new[1][1]) ** 2) ** (1 / 2)
                T = np.array([t_cur, t_cur + l1new_len])
                t_cur = t_cur + l1new_len

                instr.append([lineseg, [l1new, T]])

                T = np.array([t_cur, t_cur + abs(t2 - t1) * r])
                t_cur = t_cur + abs(t2 - t1) * r

                instr.append([arc, [c, t1, t2, r, T]])

        def BuildFunc(t, instr=instr, l=t_cur, NP=NP):
            if not (NP):
                t = t * l
            K = -1
            for k in range(len(instr)):
                if instr[k][1][-1][0] <= t <= instr[k][1][-1][1]:
                    K = k
                    break
            if K != -1:
                inst = instr[K]
                if inst[0] == lineseg:
                    x, y = lineseg(inst[1][0], inst[1][1], t)
                elif inst[0] == arc:
                    x, y = arc(inst[1][0], inst[1][1], inst[1][2], inst[1][3], inst[1][4], t)
                return [x, y]
            else:
                return -1

    return BuildFunc, t_cur






def FillPointsOptimised(V, BoundFacesGroups, CavityP, prec, minX, maxX, minY, maxY, Nx, Ny, q, att=60, fon=30, maxRo=30,
                        RefAreas=[]):
    tmp = max(Nx / (maxX - minX), Nx / (maxY - minY))
    # V1=FillPoints2(copy.deepcopy(V),minX,maxX,minY,maxY,Nx,Ny,q,att=att//2,fon=2*tmp,maxRo=3*tmp)
    V1 = FillPoints2_5(copy.deepcopy(V), minX, maxX, minY, maxY, Nx, Ny, q, att=att // 2, fon=fon, maxRo=maxRo,
                       MapMin=1.3 * tmp, MapMax=4 * tmp)
    returnDict = Triang(V1, copy.deepcopy(BoundFacesGroups), copy.deepcopy(CavityP), prec)

    V = FillPoints3(returnDict["nodes"], returnDict["cells"], returnDict["NeighbourCells"], returnDict["CellCentre"], V,
                    minX, maxX, minY, maxY, Nx, Ny, q, att, fon, maxRo, RefAreas=[])
    return V


def FillPoints3(Nodes, Cells, NeighbourCells, CellCentre, V, Xmin, Xmax, Ymin, Ymax, Nx, Ny, q, att=60, fon=50,
                maxRo=50):
    Grid = [[[] for j in range(Ny)] for i in range(Nx)]
    for i in range(len(V)):
        Grid[int((V[i][0] - Xmin - 0.0001) / (Xmax - Xmin) * Nx)][
            int((V[i][1] - Ymin - 0.0001) / (Ymax - Ymin) * Ny)].append(V[i])
    RoGrid = [[[] for j in range(Ny)] for i in range(Nx)]
    # s=(((Xmax-Xmin)/Nx)**2+((Ymax-Ymin)/Ny)**2)**(1/2)
    for i in range(Nx):
        for j in range(Ny):
            Grid[i][j] = np.array(Grid[i][j], np.float32)
            if len(Grid[i][j]) > 0:
                RoGrid[i][j] = RoPoint(Grid[i][j])
            else:
                RoGrid[i][j] = 0
    RoGrid = ApplyRefAreas(RoGrid, RefAreas, Xmin, Xmax, Ymin, Ymax, Nx, Ny)
    RoGrid = np.array(RoGrid)
    print("smoothing")
    RoGrid = RoGridSmooth(RoGrid, q, Xmax - Xmin, Ymax - Ymin)
    print("smoothing end")
    if fon != -1:
        RoGrid = MaxFrom2arrays2D(np.full(RoGrid.shape, fon), RoGrid)
    if maxRo != -1:
        RoGrid = MinFrom2arrays2D(np.full(RoGrid.shape, maxRo), RoGrid)
    ts = time.time()
    RoGrid = RoGridFromRectGrid(Cells, Nodes, RoGrid, Xmax, Xmin, Ymax, Ymin, Nx, Ny)
    print(ts - time.time())
    Vtmp = np.array(V)
    points, _ = generate_poisson_disk_samplesNP_inGrid_splited(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, Vtmp,
                                                               prec=0.0000001, K=att, N=4, MC=2, HQ=3)
    return points


@numba.njit(parallel=True)
def RoGridFromRectGrid(Cells, Nodes, RoGrid, Xmax, Xmin, Ymax, Ymin, Nx, Ny):
    rect = np.zeros((2, 2), np.float64)
    tri = np.zeros((3, 2), np.float64)
    RoGrid_new = np.zeros((len(Cells)), np.float64)
    for c in range(len(Cells)):
        MaxRo = 0
        pnts = Nodes[Cells[c]]
        for p in pnts:
            i, j = int((p[0] - Xmin - 0.0001) / (Xmax - Xmin) * Nx), int((p[1] - Ymin - 0.0001) / (Ymax - Ymin) * Ny)
            if RoGrid[i][j] > MaxRo:
                MaxRo = RoGrid[i][j]
        RoGrid_new[c] = 1 / MaxRo
    return RoGrid_new


def FillPoints2_5(V, Xmin, Xmax, Ymin, Ymax, Nx, Ny, q, att=30, fon=-1, maxRo=-1, MapMin=-1, MapMax=-1, RefAreas=[]):
    Grid = [[[] for j in range(Ny)] for i in range(Nx)]
    for i in range(len(V)):
        Grid[int((V[i][0] - Xmin - 0.0001) / (Xmax - Xmin) * Nx)][
            int((V[i][1] - Ymin - 0.0001) / (Ymax - Ymin) * Ny)].append(V[i])
    RoGrid = [[[] for j in range(Ny)] for i in range(Nx)]
    # s=(((Xmax-Xmin)/Nx)**2+((Ymax-Ymin)/Ny)**2)**(1/2)
    for i in range(Nx):
        for j in range(Ny):
            Grid[i][j] = np.array(Grid[i][j], np.float32)
            if len(Grid[i][j]) > 0:
                RoGrid[i][j] = RoPoint(Grid[i][j])
            else:
                RoGrid[i][j] = 0
    RoGrid = ApplyRefAreas(RoGrid, RefAreas, Xmin, Xmax, Ymin, Ymax, Nx, Ny)
    RoGrid = np.array(RoGrid)
    print("smoothing")
    RoGrid = RoGridSmooth(RoGrid, q, Xmax - Xmin, Ymax - Ymin)
    print("smoothing end")
    if fon != -1:
        RoGrid = MaxFrom2arrays2D(np.full(RoGrid.shape, fon), RoGrid)
    if maxRo != -1:
        RoGrid = MinFrom2arrays2D(np.full(RoGrid.shape, maxRo), RoGrid)
    if not (MapMin == -1 and MapMax == -1):
        if MapMin == -1:
            MapMin = fon
        if MapMax == -1:
            MapMax = maxRo
        mx = np.max(RoGrid)
        mn = np.min(RoGrid)
        for i in range(Nx):
            for j in range(Ny):
                RoGrid[i][j] = MapMin + (MapMax - MapMin) * (RoGrid[i][j] - mn) / (mx - mn)

    # PlotPointDensity(RoGrid,Xmin,Xmax,Ymax,Ymin)
    Vtmp = V.copy() - np.array([Xmin, Ymin])
    points = generate_poisson_disk_samplesNP(RoGrid, Vtmp, Xmax - Xmin, Ymax - Ymin, k=att)
    points = points + np.array([Xmin, Ymin])
    return points



@numba.njit
def PointInElementNS(point, p1, p2, p3, n1, n2, n3, n=np.array([0, 0, 1]), prec=0.00000001):
    if np.dot(p1 - point, p1 - point) == 0 or np.dot(p2 - point, p2 - point) == 0 or np.dot(p3 - point,
                                                                                            p3 - point) == 0:
        return True
    d1 = np.sign(0 if abs(
        np.dot(p1 - point, n1) / (np.dot(p1 - point, p1 - point) * np.dot(n1, n1)) ** (1 / 2)) < prec else np.dot(
        p1 - point, n1))
    d2 = np.sign(0 if abs(
        np.dot(p2 - point, n2) / (np.dot(p2 - point, p2 - point) * np.dot(n2, n2)) ** (1 / 2)) < prec else np.dot(
        p2 - point, n2))
    d3 = np.sign(0 if abs(
        np.dot(p3 - point, n3) / (np.dot(p3 - point, p3 - point) * np.dot(n3, n3)) ** (1 / 2)) < prec else np.dot(
        p3 - point, n3))

    D = abs(d1 + d2 + d3)
    if D == 2 or D == 3:
        return True
    else:
        return False


@numba.njit
def PointLocFS(point, Vert, Cells, NeighbourCells, start, prec):
    n = np.array([0, 0, 1])
    starttmp = start
    tmp = np.array([start])
    while True:
        # print(tmp)
        stEl = Cells[start]
        p1, p2, p3 = [Vert[i] for i in stEl]
        n1 = np.cross(p2 - p1, n)[:2]
        n2 = np.cross(p3 - p2, n)[:2]
        n3 = np.cross(p1 - p3, n)[:2]
        # print(point,p1,p2,p3)
        if PointInElementNS(point, p1, p2, p3, n1, n2, n3, n, prec):
            return start
        else:
            stP = (p1 + p2 + p3) / 3
            vec = point - stP
            C = [np.dot(vec, n1), np.dot(vec, n2), np.dot(vec, n3)]
            Dir = C.index(max(C))
            start = NeighbourCells[start][Dir]
            if start in tmp or start == -10:
                return -1
            else:
                tmp = np.append(tmp, start)


@numba.njit
def generate_poisson_disk_samplesNP_inGrid(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V, prec=0.000001, k=30,
                                           Min_sample=1.0, Max_sample=2.0):
    points = np.zeros((2 * len(V), 2), dtype=np.float64)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int64)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    t = 0
    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int64)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float64)
            points_new[:len(points)] = points
            points = points_new
        if t % 1000 == 0:
            print(t, points_num, active_points_num)
        t += 1
        idx = active_points_num - 1
        center = points[active_points[idx]]

        PL = np.argmin((CellCentre[::, 0] - center[0]) ** 2 + (CellCentre[::, 1] - center[1]) ** 2)

        min_dist = RoGrid[PL]

        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int64)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist, Min_sample, Max_sample)
            if fits_inGrid(Nodes, Cells, NeighbourCells, PL, points[SP], n_sp, p, min_dist, prec):
                points[points_num] = p
                active_points[active_points_num] = points_num
                SP[n_sp] = points_num
                points_num += 1
                active_points_num += 1
                n_sp += 1
        else:
            active_points_num -= 1
    return points[:points_num], points[len(V):points_num]


@numba.njit
def fits_inGrid(Nodes, Cells, NeighbourCells, st, SP, n_sp, query_point, min_dist, prec):
    PL = PointLocFS(query_point, Nodes, Cells, NeighbourCells, st, prec)
    if PL == -1:
        return False
    else:
        md2 = min_dist ** 2
        for i in range(n_sp):
            if (SP[i][0] - query_point[0]) ** 2 + (SP[i][1] - query_point[1]) ** 2 < md2:
                return False
    return True


@numba.njit(parallel=True)
def GridSplitter(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V, prec=0.000001, N=4, HQ=3):
    Xmin, Xmax = np.min(Nodes[::, 0]), np.max(Nodes[::, 0])
    Ymin, Ymax = np.min(Nodes[::, 1]), np.max(Nodes[::, 1])

    Nodes_grid = List()
    Nodes_grid_tmp = List()
    Cells_grid = List()
    NeighbourCells_grid = List()
    CellCentre_grid = List()
    RoGrid_grid = List()
    V_grid_tmp = List()
    V_grid = List()
    for j in range(N * N + 2):
        Nodes_grid.append(numba.typed.List.empty_list(numba.types.float64[:]))
        Nodes_grid_tmp.append(numba.typed.List.empty_list(numba.types.int64))
        Cells_grid.append(numba.typed.List.empty_list(numba.types.int32[:]))
        NeighbourCells_grid.append(numba.typed.List.empty_list(numba.types.int32[:]))
        CellCentre_grid.append(numba.typed.List.empty_list(numba.types.float64[:]))
        RoGrid_grid.append(numba.typed.List.empty_list(numba.types.float64))
        V_grid_tmp.append(numba.typed.List.empty_list(numba.types.int64))
        V_grid.append(numba.typed.List.empty_list(numba.types.float64[:]))

    cell_from_node = List()
    for i in range(len(Nodes)):
        cell_from_node.append(List.empty_list(numba.types.int64))
    for i in range(len(Cells)):
        cell_from_node[Cells[i][0]].append(i)
        cell_from_node[Cells[i][1]].append(i)
        cell_from_node[Cells[i][2]].append(i)

    VCell = List()
    for i in range(len(V)):
        VCell.append(List.empty_list(numba.types.int64))
    for i in prange(len(V)):
        ind = -1
        IND = List()
        PL = np.argmin((CellCentre[::, 0] - V[i][0]) ** 2 + (CellCentre[::, 1] - V[i][1]) ** 2)
        P = np.zeros((4), np.int64)
        P[:3] = NeighbourCells[PL]
        P[3] = PL
        for pl in P:
            if pl >= 0:
                for n in range(3):
                    pnt = Nodes[Cells[pl][n]]
                    if (pnt[0] - V[i][0]) ** 2 + (pnt[1] - V[i][1]) ** 2 <= 0.0000000000001:
                        ind = Cells[pl][n]
                        break
        if ind != -1:
            IND.extend(cell_from_node[ind])
        else:
            PL1 = PointLocFS(V[i], Nodes, Cells, NeighbourCells, PL, prec)
            if PL1 != -1:
                IND.append(PL1)
            else:
                IND.append(PL)
                print(PL, PL1, i, V[i])
                # break
        VCell[i] = IND

    CellV = List()
    for i in range(len(Cells)):
        CellV.append(List.empty_list(numba.types.int64))

    for i in range(len(VCell)):
        for j in range(len(VCell[i])):
            CellV[VCell[i][j]].append(i)

    DY = (Ymax - Ymin) / N / 20
    DX = (Xmax - Xmin) / N / 20
    Cells_grid_tmp = List()
    for i in range(len(Cells)):
        Special = False
        for p in range(2):
            if Special:
                break
            x1, y1 = Nodes[Cells[i][p]]
            x2, y2 = Nodes[Cells[i][p + 1]]
            for j in range(1, N):
                Xs = Xmin + j * (Xmax - Xmin) / N
                if Xs - DX <= x1 <= Xs + DX or Xs - DX <= x2 <= Xs + DX or (x1 <= Xs - DX and x2 >= Xs + DX) or (
                        x2 <= Xs - DX and x1 >= Xs + DX):
                    Special = True
                    break
            for k in range(1, N):
                Ys = Ymin + k * (Ymax - Ymin) / N
                if Ys - DY <= y1 <= Ys + DY or Ys - DY <= y2 <= Ys + DY or (y1 <= Ys - DY and y2 >= Ys + DY) or (
                        y2 <= Ys - DY and y1 >= Ys + DY):
                    Special = True
                    break
        x = CellCentre[i][0]
        y = CellCentre[i][1]
        j = int((x - Xmin) / (Xmax - Xmin) * N)
        if j >= N:
            j = N - 1
        k = int((y - Ymin) / (Ymax - Ymin) * N)
        if k >= N:
            k = N - 1
        inds = List()
        if Special:
            if HQ != 1:
                inds.append(j * N + k)
            inds.append(N * N)
        else:
            inds.append(j * N + k)
        tmp = List()
        for ind in inds:
            tmp.append(np.array([ind, len(Cells_grid[ind])]))
        Cells_grid_tmp.append(tmp)
        for ind in inds:
            # print(type(cells[i]),type(Cells_grid[ind]))
            Cells_grid[ind].append(np.array([Cells[i][0], Cells[i][1], Cells[i][2]], np.int32))
            RoGrid_grid[ind].append(RoGrid[i])
            CellCentre_grid[ind].append(np.array([CellCentre[i][0], CellCentre[i][1]], np.float64))
            for l in range(len(CellV[i])):
                if not (CellV[i][l] in V_grid_tmp[ind]):
                    V_grid_tmp[ind].append(CellV[i][l])

    for i in range(len(Cells)):
        sp = False
        for j in range(len(Cells_grid_tmp[i])):
            if Cells_grid_tmp[i][j][0] == N * N:
                sp = True
                break
        if sp:
            gr = List([i])
            for n in range(3):
                j = NeighbourCells[i][n]
                if j >= 0:
                    gr.append(j)
            ind = N * N + 1
            for g in gr:
                spp = False
                for j in range(len(Cells_grid_tmp[g])):
                    if Cells_grid_tmp[g][j][0] == ind:
                        spp = True
                        break
                if not (spp):
                    Cells_grid_tmp[g].append(np.array([ind, len(Cells_grid[ind])]))
                    Cells_grid[ind].append(np.array([Cells[g][0], Cells[g][1], Cells[g][2]], np.int32))
                    RoGrid_grid[ind].append(RoGrid[g])
                    CellCentre_grid[ind].append(np.array([CellCentre[g][0], CellCentre[g][1]], np.float64))
                    for l in range(len(CellV[g])):
                        if not (CellV[g][l] in V_grid_tmp[ind]):
                            V_grid_tmp[ind].append(CellV[g][l])

    for ind in prange(N * N + 2):
        for i in range(len(V_grid_tmp[ind])):
            x, y = V[V_grid_tmp[ind][i]]
            V_grid[ind].append(np.array([x, y], np.float64))

    for i in prange(N * N + 2):
        for j in range(len(Cells_grid[i])):
            NeighbourCells_grid[i].append(np.array([-10, -10, -10], np.int32))

    for c in range(len(Cells)):
        for G in Cells_grid_tmp[c]:
            ind, k = G
            for n in range(3):
                nc = NeighbourCells[c][n]
                if nc >= 0:
                    for G_nc in Cells_grid_tmp[nc]:
                        ind_nc, k_nc = G_nc
                        if ind_nc == ind:
                            NeighbourCells_grid[ind][k][n] = k_nc
                            ########

    for ind in prange(N * N + 2):
        for k in range(len(Cells_grid[ind])):
            for n in range(3):
                if not (Cells_grid[ind][k][n] in Nodes_grid_tmp[ind]):
                    Nodes_grid_tmp[ind].append(Cells_grid[ind][k][n])

    for ind in prange(N * N + 2):
        for k in range(len(Cells_grid[ind])):
            for n in range(3):
                Cells_grid[ind][k][n] = Nodes_grid_tmp[ind].index(Cells_grid[ind][k][n])

    for ind in prange(N * N + 2):
        for i in range(len(Nodes_grid_tmp[ind])):
            Nodes_grid[ind].append(Nodes[Nodes_grid_tmp[ind][i]])

    for ind in prange(N * N):
        Nodes_ = Nodes_grid[ind]
        Cells_ = Cells_grid[ind]
        NeighbourCells_ = NeighbourCells_grid[ind]
        RoGrid_ = RoGrid_grid[ind]
        PhantomPoints = List()
        for i in range(len(Cells_)):
            for j in range(3):
                if NeighbourCells_[i][j] < 0:
                    p1 = Nodes_[Cells_[i][j]]
                    p2 = Nodes_[Cells_[i][(j + 1) % 3]]
                    ro = RoGrid_[i] * 0.7
                    l = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2)
                    Nu = round(l / ro)
                    if Nu > 1:
                        dl = l / Nu
                        for k in range(1, Nu):
                            PhantomPoints.append(p1 + (p2 - p1) * dl / l * k)
        V_grid[ind].extend(PhantomPoints)
    return Xmin, Xmax, Ymin, Ymax, Nodes_grid, Cells_grid, NeighbourCells_grid, CellCentre_grid, RoGrid_grid, V_grid


def generate_poisson_disk_samplesNP_inGrid_splited(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V, prec=0.000001,
                                                   K=30, N=10, MC=1, HQ=3):
    ts = time.time()
    Xmin, Xmax, Ymin, Ymax, Nodes_grid_nb, Cells_grid_nb, NeighbourCells_grid_nb, CellCentre_grid_nb, RoGrid_grid_nb, V_grid_nb = GridSplitter(
        Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V, prec=prec, N=N, HQ=HQ)
    Nodes_grid = [[] for j in range(N * N + 2)]
    Cells_grid = [[] for j in range(N * N + 2)]
    NeighbourCells_grid = [[] for j in range(N * N + 2)]
    CellCentre_grid = [[] for j in range(N * N + 2)]
    RoGrid_grid = [[] for j in range(N * N + 2)]
    V_grid = [[] for j in range(N * N + 2)]
    for i in range(N ** 2 + 2):
        Nodes_grid[i] = np.array(Nodes_grid_nb[i], np.float64)
        Cells_grid[i] = list(Cells_grid_nb[i])
        NeighbourCells_grid[i] = list(NeighbourCells_grid_nb[i])
        CellCentre_grid[i] = list(CellCentre_grid_nb[i])
        RoGrid_grid[i] = list(RoGrid_grid_nb[i])
        V_grid[i] = np.array(V_grid_nb[i], np.float64)
    # print("-------------------- DONE --------------------",time.time()-ts)

    POINTS = list(V.copy())
    if MC == 1:
        with Manager() as manager:
            return_dict = manager.dict()
            processes = []
            for ind in range(N * N):
                Nodes_ = np.array(Nodes_grid[ind])
                Cells_ = np.array(Cells_grid[ind])
                NeighbourCells_ = np.array(NeighbourCells_grid[ind])
                CellCentre_ = np.array(CellCentre_grid[ind])
                RoGrid_ = np.array(RoGrid_grid[ind])
                V_ = np.array(V_grid[ind])
                processes.append(Process(target=generate_poisson_disk_samplesNP_inGrid_worker, args=(
                return_dict, ind, Nodes_, Cells_, NeighbourCells_, CellCentre_, RoGrid_, V_, prec, K)))
            for p in processes:
                p.start()
            for p in processes:
                p.join()
            for i, data in return_dict.items():
                POINTS.extend(data[1])
    elif MC == 0:
        for ind in range(N * N):
            Nodes_ = np.array(Nodes_grid[ind])
            Cells_ = np.array(Cells_grid[ind])
            NeighbourCells_ = np.array(NeighbourCells_grid[ind])
            CellCentre_ = np.array(CellCentre_grid[ind])
            RoGrid_ = np.array(RoGrid_grid[ind])
            V_ = np.array(V_grid[ind])
            points, new_points = generate_poisson_disk_samplesNP_inGrid(Nodes_, Cells_, NeighbourCells_, CellCentre_,
                                                                        RoGrid_, V_, prec, K)
            POINTS.extend(new_points)
    elif MC == 2:
        Nodes_grid_nb = List()
        Cells_grid_nb = List()
        NeighbourCells_grid_nb = List()
        CellCentre_grid_nb = List()
        RoGrid_grid_nb = List()
        V_grid_nb = List()
        for ind in range(N * N):
            Nodes_grid_nb.append(np.array(Nodes_grid[ind]))
            Cells_grid_nb.append(np.array(Cells_grid[ind]))
            NeighbourCells_grid_nb.append(np.array(NeighbourCells_grid[ind]))
            CellCentre_grid_nb.append(np.array(CellCentre_grid[ind]))
            RoGrid_grid_nb.append(np.array(RoGrid_grid[ind]))
            V_grid_nb.append(np.array(V_grid[ind]))
        print("---------MC=2---------")
        res = generate_numba_parallel(Nodes_grid_nb, Cells_grid_nb, NeighbourCells_grid_nb, CellCentre_grid_nb,
                                      RoGrid_grid_nb, V_grid_nb, prec, K)
        for r in res:
            POINTS.extend(r)

    if HQ > 1:
        ind = N * N
        Nodes_ = np.array(Nodes_grid[ind])
        Cells_ = np.array(Cells_grid[ind])
        NeighbourCells_ = np.array(NeighbourCells_grid[ind])
        CellCentre_ = np.array(CellCentre_grid[ind])
        RoGrid_ = np.array(RoGrid_grid[ind])
        PhantomPoints = []
        for i in range(len(Cells_)):
            for j in range(3):
                if NeighbourCells_[i][j] < 0:
                    p1 = Nodes_[Cells_[i][j]]
                    p2 = Nodes_[Cells_[i][(j + 1) % 3]]
                    ro = RoGrid_[i] * 1.3
                    l = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2)
                    Nu = int(l / ro)
                    if Nu > 1:
                        dl = l / Nu
                        for k in range(1, Nu):
                            PhantomPoints.append(p1 + (p2 - p1) * dl / l * k)
        # print("sp points",len(CellCentre_))
        Sp_points = findSpPointsPar(CellCentre_, np.array(POINTS[len(V):]), Nodes_, Cells_, NeighbourCells_, prec)
        V_grid[ind] = list(V_grid[ind])
        V_grid[ind].extend(PhantomPoints)
        V_grid[ind].extend(Sp_points)
        V_ = np.array(V_grid[ind])
        points, new_points = generate_poisson_disk_samplesNP_inGrid(Nodes_, Cells_, NeighbourCells_, CellCentre_,
                                                                    RoGrid_, V_, prec, 1 + int(K / 2))
        POINTS.extend(new_points)

    if HQ == 1:
        ind = N * N + 1
        Nodes_ = np.array(Nodes_grid[ind])
        Cells_ = np.array(Cells_grid[ind])
        NeighbourCells_ = np.array(NeighbourCells_grid[ind])
        CellCentre_ = np.array(CellCentre_grid[ind])
        RoGrid_ = np.array(RoGrid_grid[ind])
        PhantomPoints = []
        for i in range(len(Cells_)):
            for j in range(3):
                if NeighbourCells_[i][j] < 0:
                    p1 = Nodes_[Cells_[i][j]]
                    p2 = Nodes_[Cells_[i][(j + 1) % 3]]
                    ro = RoGrid_[i] * 1
                    l = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** (1 / 2)
                    Nu = int(l / ro)
                    if Nu > 1:
                        dl = l / Nu
                        for k in range(1, Nu):
                            PhantomPoints.append(p1 + (p2 - p1) * dl / l * k)

        # print("sp points",len(CellCentre_))
        # PlotGrid(Nodes_,Cells_,Dims=[0,0,0,0])
        Sp_points = findSpPointsPar(CellCentre_, np.array(POINTS[len(V):]), Nodes_, Cells_, NeighbourCells_, prec)
        print("---------", len(POINTS[len(V):]), len(Sp_points), len(V_grid[ind]))
        V_grid[ind] = list(V_grid[ind])
        V_grid[ind].extend(PhantomPoints)
        V_grid[ind].extend(Sp_points)
        V_ = np.array(V_grid[ind])
        points, new_points = generate_poisson_disk_samplesNP_inGrid(Nodes_, Cells_, NeighbourCells_, CellCentre_,
                                                                    RoGrid_, V_, prec, K)
        POINTS.extend(new_points)
    elif HQ == 2:
        POINTS = np.array(POINTS)
        ind = N * N + 1
        Nodes_ = np.array(Nodes_grid[ind])
        Cells_ = np.array(Cells_grid[ind])
        NeighbourCells_ = np.array(NeighbourCells_grid[ind])
        CellCentre_ = np.array(CellCentre_grid[ind])
        RoGrid_ = np.array(RoGrid_grid[ind])
        POINTS = delClosePoints4(POINTS, len(V), RoGrid_, CellCentre_, Cells_, Nodes_, NeighbourCells_)
    elif HQ == 3:
        POINTS = np.array(POINTS)
        ind = N * N
        Nodes_ = np.array(Nodes_grid[ind])
        Cells_ = np.array(Cells_grid[ind])
        NeighbourCells_ = np.array(NeighbourCells_grid[ind])
        CellCentre_ = np.array(CellCentre_grid[ind])
        RoGrid_ = np.array(RoGrid_grid[ind])
        POINTS = delClosePoints0par(POINTS, len(V), RoGrid, CellCentre)

    POINTS = np.array(POINTS)
    return POINTS, POINTS[len(V):]


@numba.njit(parallel=True)
def generate_numba_parallel(Nodes_grid_nb, Cells_grid_nb, NeighbourCells_grid_nb, CellCentre_grid_nb, RoGrid_grid_nb,
                            V_grid_nb, prec, K):
    results = List()
    for i in prange(len(Nodes_grid_nb)):
        result = generate_poisson_disk_samplesNP_inGrid(Nodes_grid_nb[i], Cells_grid_nb[i], NeighbourCells_grid_nb[i],
                                                        CellCentre_grid_nb[i], RoGrid_grid_nb[i], V_grid_nb[i], prec, K)
        results.append(result[1])
    return results


@numba.njit(parallel=True)
def findSpPointsPar(CellCentre_, points, Nodes_, Cells_, NeighbourCells_, prec):
    Sp_points_mask = np.zeros((len(points)))
    n = 40
    dI = int(len(points) / n)
    Js = np.zeros(n, np.int64)
    Is = np.zeros(n, np.int64)
    for k in range(n):
        Js[k] = k * dI
        Is[k] = (k + 1) * dI
    Is[-1] = len(points)
    for k in prange(n):
        for i in range(Js[k], Is[k]):
            if i % 10000 == 0:
                print(i)
            p = points[i]
            st = np.argmin((CellCentre_[::, 0] - p[0]) ** 2 + (CellCentre_[::, 1] - p[1]) ** 2)
            PL = PointLocFS(p, Nodes_, Cells_, NeighbourCells_, st, prec)
            if PL != -1:
                Sp_points_mask[i] = 1
    Sp_points = np.zeros((len(points), 2))
    num_Sp_points = 0
    for i in range(len(points)):
        if Sp_points_mask[i] == 1:
            Sp_points[num_Sp_points] = points[i]
            num_Sp_points += 1
    return Sp_points[:num_Sp_points]


@numba.njit(parallel=True)
def delClosePoints0par(points, initNum, RoGrid, CellCentre):
    points_new_mask = np.zeros((len(points)))
    points_new_mask[:initNum] = np.ones((initNum))
    l = len(points)
    n = 40
    Js = np.zeros((n), np.int64)
    Js[0] = initNum
    Is = np.zeros((n), np.int64)
    dN = (initNum + l - 1) * (l - 1 - initNum) - (l - 1) / 2 * l + initNum / 2 * (initNum + 1)
    dN = dN / n
    for k in range(n):
        if k < n - 1:
            j = Js[k]
            Is[k] = int((initNum + l - 1.5) - (
                        (initNum + l - 1.5) ** 2 + 2 * (j * (j + 1) / 2 - dN - (initNum + l - 1) * j)) ** (1 / 2))
            Js[k + 1] = Is[k]
        else:
            Is[k] = l - 1
    for k in prange(n):
        for i in range(Js[k], Is[k]):
            p = points[i]
            st = np.argmin((CellCentre[::, 0] - p[0]) ** 2 + (CellCentre[::, 1] - p[1]) ** 2)
            MD2 = (RoGrid[st] * 0.9) ** 2
            if i % 10000 == 0:
                print(i)
            app = True
            for j in range(i + 1, len(points)):
                d2 = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
                if d2 < MD2:
                    app = False
                    break
            if app:
                for j in range(initNum):
                    d2 = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
                    if d2 < MD2:
                        app = False
                        break
            if app:
                points_new_mask[i] = 1
    points_new = np.zeros((len(points), 2))
    num_points_new = 0
    for i in range(len(points)):
        if points_new_mask[i] == 1:
            points_new[num_points_new] = points[i]
            num_points_new += 1
    return points_new[:num_points_new]


@numba.njit(parallel=True)
def delClosePoints4(points, initNum, RoGrid, CellCentre, Cells, Nodes, NeighbourCells):
    n = np.array([0, 0, 1])
    points_new_mask = np.zeros((len(points)))
    points_new_mask[:initNum] = np.ones((initNum))
    l = len(points)
    n = 40
    Js = np.zeros((n), np.int64)
    Js[0] = initNum
    Is = np.zeros((n), np.int64)
    dN = (initNum + l - 1) * (l - 1 - initNum) - (l - 1) / 2 * l + initNum / 2 * (initNum + 1)
    dN = dN / n
    for k in range(n):
        if k < n - 1:
            j = Js[k]
            Is[k] = int((initNum + l - 1.5) - (
                        (initNum + l - 1.5) ** 2 + 2 * (j * (j + 1) / 2 - dN - (initNum + l - 1) * j)) ** (1 / 2))
            Js[k + 1] = Is[k]
        else:
            Is[k] = l - 1
    for k in prange(n):
        for i in range(Js[k], Is[k]):
            p = points[i]
            if i % 10000 == 0:
                print(i)
            chk = False
            st = np.argmin((CellCentre[::, 0] - p[0]) ** 2 + (CellCentre[::, 1] - p[1]) ** 2)
            PL = PointLocFS(p, Nodes, Cells, NeighbourCells, st, 0.00000001)
            if PL != -1:
                MD2 = (RoGrid[st] * 0.9) ** 2
                app = True
                for j in range(i + 1, len(points)):
                    d2 = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
                    if d2 < MD2:
                        app = False
                        break
                if app:
                    for j in range(initNum):
                        d2 = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
                        if d2 < MD2:
                            app = False
                            break
                if app:
                    points_new_mask[i] = 1
            else:
                points_new_mask[i] = 1
    points_new = np.zeros((len(points), 2))
    num_points_new = 0
    for i in range(len(points)):
        if points_new_mask[i] == 1:
            points_new[num_points_new] = points[i]
            num_points_new += 1
    return points_new[:num_points_new]




@numba.njit(parallel=True)
def tmp_mindistnum(points, ro, initNum):
    M = np.ones((len(points))) * 10000
    MD2 = (ro * 0.9) ** 2
    M1 = np.zeros((len(points)))
    for i in prange(0, len(points) - 1):
        for j in range(i + 1, len(points)):
            d2 = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
            if d2 < M[i]:
                M[i] = d2
            if d2 < MD2 and j >= initNum:
                M1[i] = 1
    return np.sum(M1), np.min(M) ** (1 / 2)




def PlotGrid(Nodes, Cells, Dims=[0, 0, 0, 0]):
    fig, ax = plt.subplots()
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.set_title("Mesh")
    for i in range(len(Cells)):
        nds = Nodes[Cells[i]]
        for j in range(3):
            X = [nds[j][0], nds[(j + 1) % 3][0]]
            Y = [nds[j][1], nds[(j + 1) % 3][1]]
            if Dims == [0, 0, 0, 0] or (Dims[0] < X[0] < Dims[1] and Dims[2] < Y[0] < Dims[3]):
                plt.plot(X, Y, color=[1, 0, 0], linewidth=0.5)

    if Dims != [0, 0, 0, 0]:
        plt.axis(Dims)
        r = max(Dims[1] - Dims[0], Dims[3] - Dims[2]) / 60
    else:
        Dims = [i * 1.05 for i in plt.axis()]
        plt.axis(Dims)
    plt.show()



def SubDivBounds(Nodes, CellCentre, RoGrid, BoundFacesGroups):
    New_V = Nodes.copy()
    # print(New_V)
    New_BoundFacesGroups = copy.deepcopy(BoundFacesGroups)
    for i in range(len(BoundFacesGroups)):
        New_BoundFacesGroups[i] = list(New_BoundFacesGroups[i])
        j = 0
        while j < len(New_BoundFacesGroups[i]):
            f = New_BoundFacesGroups[i][j]
            center = (New_V[f[0]] + New_V[f[1]]) / 2
            c = np.argmin((CellCentre[::, 0] - center[0]) ** 2 + (CellCentre[::, 1] - center[1]) ** 2)
            l = ((New_V[f[0]][0] - New_V[f[1]][0]) ** 2 + (New_V[f[0]][1] - New_V[f[1]][1]) ** 2) ** (1 / 2)
            # print(l,RoGrid[c],l/RoGrid[c])
            N = round(l / RoGrid[c])
            if N > 1:
                New_BoundFacesGroups[i].pop(j)
                dl = l / N
                lp = f[0]
                for k in range(1, N):
                    Dl = dl * k
                    new_point = np.array([New_V[f[0]] + (New_V[f[1]] - New_V[f[0]]) * Dl / l])
                    New_V = np.append(New_V, new_point, axis=0)
                    New_BoundFacesGroups[i].insert(j, [lp, len(New_V) - 1])
                    lp = len(New_V) - 1
                New_BoundFacesGroups[i].insert(j, [lp, f[1]])
                j += N - 1
            else:
                j += 1
        New_BoundFacesGroups[i] = np.array(New_BoundFacesGroups[i])

    return New_V, New_BoundFacesGroups



def ImportRes(file):
    with open(file, 'r') as json_file:
        Res = json.load(json_file)
        Res["Flow"] = np.array(Res["Flow"])
        Res["cell_centres"] = np.array(Res["cell_centres"])
    return Res


@numba.njit
def GridToGridInterpolation(CellCentres, U, CellCentres_new):
    U_new = np.zeros((len(CellCentres_new), len(U[0])), np.float32)
    for i in range(len(CellCentres_new)):
        j = np.argmin(
            (CellCentres[::, 0] - CellCentres_new[i][0]) ** 2 + (CellCentres[::, 1] - CellCentres_new[i][1]) ** 2)
        U_new[i] = U[j].copy()
    return U_new


def ImportMesh(file):
    with open(file, 'r') as json_file:
        Mesh = json.load(json_file)
        for key in Mesh.keys():
            try:
                Mesh[key] = np.array(Mesh[key])
            except:
                pass
    return Mesh


def RoGridFromFile(CellCentres, NeighbourNodes, file, TargetDeltaP, TargetDeltaUV, TargetDeltaRo, MinDelta, MaxDelta):
    Res = ImportRes(file)
    U_file = Res["Flow"]
    CellCentres_file = Res["cell_centres"]
    params = Res["Params"]
    g = params['g']
    mu = params['mu']
    N_Comp = params['N_Comp']
    MD = params['Multicomponent Flow']
    U_host = GridToGridInterpolation(CellCentres_file, U_file, CellCentres)
    RoGrid = []
    for i in range(len(U_host)):
        c = U_host[i]
        nb_ = NeighbourNodes[i]
        nb_ind = []
        nb = []
        for j in range(len(nb_)):
            if nb_[j] >= 0:
                nb_ind.append(nb_[j])
                nb.append(U_host[nb_[j]])
        Ls = [
            ((CellCentres[i][0] - CellCentres[ind][0]) ** 2 + (CellCentres[i][1] - CellCentres[ind][1]) ** 2) ** (1 / 2)
            for ind in nb_ind]
        dRo = max([abs(c[0] - nb[j][0]) / Ls[j] for j in range(len(nb))])
        dUV = max(max([abs(c[1] / c[0] - nb[j][1] / nb[j][0]) / Ls[j] for j in range(len(nb))]),
                  max([abs(c[2] / c[0] - nb[j][2] / nb[j][0]) / Ls[j] for j in range(len(nb))]))
        Ps = []
        if MD:
            g_ = CompG_CP(c[4:], mu, g, N_Comp)
        p = CompP_CP(c[0], c[1], c[2], c[3], g_)
        Ps.append(p)
        for nbj in nb:
            if MD:
                g_ = CompG_CP(nbj[4:], mu, g, N_Comp)
            p = CompP_CP(nbj[0], nbj[1], nbj[2], nbj[3], g_)
            Ps.append(p)
        dP = max([abs(Ps[0] - Ps[j]) / Ls[j - 1] for j in range(1, len(Ps))])
        mx = min([TargetDeltaRo / dRo, TargetDeltaUV / dUV, TargetDeltaP / dP])
        mx = max(mx, MinDelta)
        mx = min(MaxDelta, mx)
        RoGrid.append(mx)
    RoGrid = np.array(RoGrid)
    return RoGrid


def CompG_CP(ros, mu, gs, N_Comp):
    g_tmp = 0
    for k in range(N_Comp):
        g_tmp += ros[k] / mu[k]
    g = g_tmp
    g_tmp = 0
    for k in range(N_Comp):
        g_tmp += ros[k] / mu[k] / (gs[k] - 1)
    g = g / g_tmp + np.float32(1)
    return g


def CompP_CP(U0, U1, U2, U3, g):
    return (g - np.float32(1)) * (U3 * U0 - np.float32(0.5) * (U1 ** np.float32(2) + U2 ** np.float32(2))) / U0


