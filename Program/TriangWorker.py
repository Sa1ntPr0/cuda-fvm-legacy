import numba
import numpy as np
import random
import numba


def generate_worker(return_dict, i):
    A = np.array([j for j in range(10000)])
    return_dict[i] = A


def generate_poisson_disk_samplesNP_inGrid_worker(return_dict, i, Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V,
                                                  prec, k):
    points, new_points = generate_poisson_disk_samplesNP_inGrid(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V,
                                                                prec, k)
    return_dict[i] = [points, new_points]


@numba.njit
def spawn_point1(p, min_dist):
    r, fi = (random.random() * 1 + 1) * min_dist, random.random() * 2 * np.pi
    n = np.zeros((2))
    n[0] = p[0] + r * np.cos(fi)
    n[1] = p[1] + r * np.sin(fi)
    return n


@numba.njit
def PointInElementN(point, p1, p2, p3, n1, n2, n3, n=np.array([0, 0, 1]), prec=0.0000001):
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
        if PointInElementN(point, p1, p2, p3, n1, n2, n3, n, prec):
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
def generate_poisson_disk_samplesNP_inGrid(Nodes, Cells, NeighbourCells, CellCentre, RoGrid, V, prec=0.000001, k=30):
    points = np.zeros((2 * len(V), 2), dtype=np.float64)
    points[:len(V)] = V
    points_num = len(V)
    active_points = np.zeros((2 * points_num), dtype=np.int64)
    for i in range(points_num):
        active_points[i] = i
    active_points_num = points_num

    while active_points_num > 0:
        if len(active_points) < active_points_num + 10:
            active_points_new = np.zeros((active_points_num + 10000), dtype=np.int64)
            active_points_new[:len(active_points)] = active_points
            active_points = active_points_new
        if len(points) < points_num + 10:
            points_new = np.zeros((points_num + 10000, 2), dtype=np.float64)
            points_new[:len(points)] = points
            points = points_new
        idx = active_points_num - 1
        center = points[active_points[idx]]

        PL = np.argmin((CellCentre[::, 0] - center[0]) ** 2 + (CellCentre[::, 1] - center[1]) ** 2)

        min_dist = RoGrid[PL]

        SP_tmp = np.where((points[::, 0] - center[0]) ** 2 + (points[::, 1] - center[1]) ** 2 < min_dist ** 2 * 16)[0]
        SP = np.zeros((len(SP_tmp) + k), dtype=np.int64)
        SP[:len(SP_tmp)] = SP_tmp
        n_sp = len(SP_tmp)

        for i in range(k):
            p = spawn_point1(center, min_dist)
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