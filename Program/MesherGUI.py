import numpy as np
import numba
import copy
import time
import math
import json
import sys

from PyQt5.QtCore import Qt
from PyQt5.QtOpenGL import QGLWidget
from PyQt5.QtWidgets import (QToolBar, QTreeView, QHBoxLayout, QGroupBox, QTableWidget, QTableWidgetItem, QHeaderView,
                             QAbstractItemView, QComboBox, QMainWindow, QMenu, QDialog, QPushButton, QLabel, QFileDialog,
                             QApplication, QWidget, QLineEdit, QVBoxLayout, QCheckBox)
from PyQt5.QtGui import QStandardItemModel, QStandardItem

from OpenGL.GL import *

from TextRender import TextRenderer
import Mesher as DT



def insertPoint(Loc, point, RD):
    # print(RD)
    Nodes, Cells, NeighbourCells = RD["nodes"], RD["cells"], RD["NeighbourCells"]
    Faces, cell_from_face, face_from_cell = RD["faces"], RD["cell_from_face"], RD["face_from_cell"]
    BoundCells, BCell_from_cell, face_from_node = RD["BoundCells"], RD["boundary_cell_from_cell"], RD["face_from_node"]
    cell_from_node, Normals, Normals_sign = RD["cell_from_node"], RD["normals"], RD["normals_signs"]
    Faces_Areas, Cells_Volumes, CellCentre = RD["Faces_Areas"], RD["Cells_Volumes"], RD["CellCentre"]
    BFace_from_face = RD["boundary_face_from_face"]
    BFace_from_face = np.append(BFace_from_face, np.array([-1, -1, -1]), axis=0)
    Normals = np.append(Normals, np.array([[0, 0], [0, 0], [0, 0]]), axis=0)
    Normals_sign = np.append(Normals_sign, np.array([[1, 1, 1], [1, 1, 1]]), axis=0)
    Faces_Areas = np.append(Faces_Areas, np.array([1, 1, 1]), axis=0)
    Cells_Volumes = np.append(Cells_Volumes, np.array([-1, -1]), axis=0)
    CellCentre = np.append(CellCentre, np.array([[0, 0], [0, 0]]), axis=0)
    Plen = len(Nodes)
    Flen = len(Faces)
    Clen = len(Cells)
    chFaces = [Flen, Flen + 1, Flen + 2]
    chFaces.extend(face_from_cell[Loc])
    Faces = np.append(Faces, np.array([[Plen, Cells[Loc][1]]], np.int64), axis=0)
    face_from_node[Cells[Loc][1]].append(Flen)
    Faces = np.append(Faces, np.array([[Cells[Loc][2], Plen]], np.int64), axis=0)
    face_from_node[Cells[Loc][2]].append(Flen + 1)
    Faces = np.append(Faces, np.array([[Cells[Loc][0], Plen]], np.int64), axis=0)
    face_from_node[Cells[Loc][0]].append(Flen + 2)

    cell_from_face = np.append(cell_from_face, np.array([[Clen, Loc]], np.int64), axis=0)
    cell_from_face = np.append(cell_from_face, np.array([[Clen, Clen + 1]], np.int64), axis=0)
    cell_from_face = np.append(cell_from_face, np.array([[Clen + 1, Loc]], np.int64), axis=0)

    cell_from_face[face_from_cell[Loc][0]] = [NeighbourCells[Loc][0] if NeighbourCells[Loc][0] != -10 else Loc, Loc]
    cell_from_face[face_from_cell[Loc][1]] = [NeighbourCells[Loc][1] if NeighbourCells[Loc][1] != -10 else Clen, Clen]
    cell_from_face[face_from_cell[Loc][2]] = [NeighbourCells[Loc][2] if NeighbourCells[Loc][2] != -10 else Clen + 1,
                                              Clen + 1]

    face_from_cell = np.append(face_from_cell, np.array([[Flen, face_from_cell[Loc][1], Flen + 1]], np.int64), axis=0)
    face_from_cell = np.append(face_from_cell, np.array([[Flen + 1, face_from_cell[Loc][2], Flen + 2]], np.int64),
                               axis=0)
    face_from_cell[Loc] = [Flen + 2, face_from_cell[Loc][0], Flen]

    Nodes = np.append(Nodes, np.array([point]), axis=0)
    BCell_from_cell = np.append(BCell_from_cell, np.array([-1, -1], np.int64))
    Cells = np.append(Cells, np.array([[Plen, Cells[Loc][1], Cells[Loc][2]]], np.int64), axis=0)
    cell_from_node[Cells[Loc][1]].append(Clen)
    cell_from_node[Cells[Loc][2]].append(Clen)
    NeighbourCells = np.append(NeighbourCells, np.array([[Loc, NeighbourCells[Loc][1], Clen + 1]], np.int64), axis=0)
    b = 0
    if NeighbourCells[Loc][1] != -10:
        NeighbourCells[NeighbourCells[Loc][1]][find_index(NeighbourCells[NeighbourCells[Loc][1]], Loc)] = Clen
    else:
        b = 1
        BoundCells[BCell_from_cell[Loc]] = Clen
        BCell_from_cell[Clen] = BCell_from_cell[Loc]
    Cells = np.append(Cells, np.array([[Plen, Cells[Loc][2], Cells[Loc][0]]], np.int64), axis=0)
    cell_from_node[Cells[Loc][2]].append(Clen + 1)
    cell_from_node[Cells[Loc][0]].append(Clen + 1)
    NeighbourCells = np.append(NeighbourCells, np.array([[Clen, NeighbourCells[Loc][2], Loc]], np.int64), axis=0)
    if NeighbourCells[Loc][2] != -10:
        NeighbourCells[NeighbourCells[Loc][2]][find_index(NeighbourCells[NeighbourCells[Loc][2]], Loc)] = Clen + 1
    else:
        if b == 0:
            BoundCells[BCell_from_cell[Loc]] = Clen + 1
            BCell_from_cell[Clen + 1] = BCell_from_cell[Loc]
        else:
            BoundCells = np.append(BoundCells, Clen + 1)
            BCell_from_cell[Clen + 1] = len(BoundCells) - 1
        b = 2
    if NeighbourCells[Loc][0] == -10:
        if b == 0:
            pass
        elif b == 1 or b == 2:
            BoundCells = np.append(BoundCells, Loc)
            BCell_from_cell[Loc] = len(BoundCells) - 1
    else:
        BCell_from_cell[Loc] = -1
    cell_from_node[Cells[Loc][2]].pop(cell_from_node[Cells[Loc][2]].index(Loc))  #####
    Cells[Loc] = [Plen, Cells[Loc][0], Cells[Loc][1]]
    chCells = [Loc, Clen, Clen + 1]
    for n in NeighbourCells[Loc]:
        if n != -10:
            chCells.append(n)
    NeighbourCells[Loc] = [Clen + 1, NeighbourCells[Loc][0], Clen]

    face_from_node.append([Flen, Flen + 1, Flen + 2])
    cell_from_node.append([Loc, Clen, Clen + 1])
    Changed = {"cells": chCells, "faces": chFaces}
    Normals, Normals_sign, Faces_Areas, Cells_Volumes, CellCentre = UpdateMeshProp(Changed, Nodes, Faces, Cells,
                                                                                   face_from_cell, cell_from_face,
                                                                                   Normals, Normals_sign, Faces_Areas,
                                                                                   Cells_Volumes, CellCentre)
    RD["nodes"], RD["cells"], RD["NeighbourCells"] = Nodes, Cells, NeighbourCells
    RD["faces"], RD["cell_from_face"], RD["face_from_cell"] = Faces, cell_from_face, face_from_cell
    RD["BoundCells"], RD["boundary_cell_from_cell"], RD["face_from_node"] = BoundCells, BCell_from_cell, face_from_node
    RD["cell_from_node"], RD["normals"], RD["normals_signs"] = cell_from_node, Normals, Normals_sign
    RD["Faces_Areas"], RD["Cells_Volumes"], RD["CellCentre"] = Faces_Areas, Cells_Volumes, CellCentre
    RD["boundary_face_from_face"] = BFace_from_face
    # print(RD)
    return RD


@numba.njit
def find_index(array, value):
    for idx in range(len(array)):
        if array[idx] == value:
            return idx
    return -100


def Swap(face, RD):
    Cells, NeighbourCells, Faces = RD["cells"], RD["NeighbourCells"], RD["faces"]
    cell_from_face, face_from_cell, cell_from_node = RD["cell_from_face"], RD["face_from_cell"], RD["cell_from_node"]
    Normals, Normals_sign, Nodes = RD["normals"], RD["normals_signs"], RD["nodes"]
    Faces_Areas, Cells_Volumes, CellCentre = RD["Faces_Areas"], RD["Cells_Volumes"], RD["CellCentre"]
    BoundCells, BCell_from_cell, face_from_node = RD["BoundCells"], RD["boundary_cell_from_cell"], RD["face_from_node"]
    # print(RD)
    e1, e2 = cell_from_face[face]
    if e1 != e2:
        e1, e2 = int(e1), int(e2)
        OpSide1 = find_index(NeighbourCells[e1], e2)
        v1 = (OpSide1 - 1) % 3
        OpSide2 = find_index(NeighbourCells[e2], e1)
        v2 = (OpSide2 - 1) % 3

        Faces[face_from_cell[e1][OpSide1]] = [Cells[e1][v1], Cells[e2][v2]]
        f = int(face_from_cell[e1][OpSide1])
        chCells = [e1, e2]
        for nb in NeighbourCells[e1]:
            if nb != -10 and not (nb in chCells):
                chCells.append(nb)
        for nb in NeighbourCells[e2]:
            if nb != -10 and not (nb in chCells):
                chCells.append(nb)
        chFaces = [f, face_from_cell[e1][(OpSide1 - 1) % 3], face_from_cell[e1][(OpSide1 + 1) % 3],
                   face_from_cell[e2][(OpSide2 - 1) % 3], face_from_cell[e2][(OpSide2 + 1) % 3]]

        cell_from_face[face_from_cell[e1][v1]] = [e2, NeighbourCells[e1][v1] if NeighbourCells[e1][v1] != -10 else e2]
        cell_from_face[face_from_cell[e2][v2]] = [e1, NeighbourCells[e2][v2] if NeighbourCells[e2][v2] != -10 else e1]

        f11 = face_from_cell[e1][v1]
        face_from_cell[e1] = [face_from_cell[e1][OpSide1], face_from_cell[e2][v2], face_from_cell[e1][(v1 - 1) % 3]]
        face_from_cell[e2] = [face_from_cell[e1][0], f11, face_from_cell[e2][(v2 - 1) % 3]]

        if NeighbourCells[e1][v1] != -10:
            NeighbourCells[NeighbourCells[e1][v1]][find_index(NeighbourCells[NeighbourCells[e1][v1]], e1)] = e2
        if NeighbourCells[e2][v2] != -10:
            NeighbourCells[NeighbourCells[e2][v2]][find_index(NeighbourCells[NeighbourCells[e2][v2]], e2)] = e1

        cell_from_node[Cells[e1][v1]].append(e2)
        cell_from_node[Cells[e1][(v1 - 1) % 3]].pop(cell_from_node[Cells[e1][(v1 - 1) % 3]].index(e2))
        cell_from_node[Cells[e1][(v1 + 1) % 3]].pop(cell_from_node[Cells[e1][(v1 + 1) % 3]].index(e1))
        cell_from_node[Cells[e2][v2]].append(e1)

        face_from_node[Cells[e1][v1]].append(f)
        face_from_node[Cells[e1][(v1 - 1) % 3]].pop(face_from_node[Cells[e1][(v1 - 1) % 3]].index(f))
        face_from_node[Cells[e1][(v1 + 1) % 3]].pop(face_from_node[Cells[e1][(v1 + 1) % 3]].index(f))
        face_from_node[Cells[e2][v2]].append(f)

        BC_o = []
        if -10 in NeighbourCells[e1]:
            BC_o.append(e1)
        if -10 in NeighbourCells[e2]:
            BC_o.append(e2)

        old_e1 = Cells[e1].copy()
        old_e2 = Cells[e2].copy()
        old_Ne1 = NeighbourCells[e1].copy()
        old_Ne2 = NeighbourCells[e2].copy()

        Cells[e1] = [old_e1[v1], old_e2[v2], old_e1[(v1 - 1) % 3]]
        NeighbourCells[e1] = [e2, old_Ne2[v2], old_Ne1[(v1 - 1) % 3]]

        Cells[e2] = [old_e2[v2], old_e1[v1], old_e2[(v2 - 1) % 3]]
        NeighbourCells[e2] = [e1, old_Ne1[v1], old_Ne2[(v2 - 1) % 3]]
        BC = []
        if -10 in NeighbourCells[e1]:
            BC.append(e1)
        if -10 in NeighbourCells[e2]:
            BC.append(e2)
        if (len(BC) == 2 and len(BC_o) == 2) or len(BC_o) == 0:
            pass
        elif (len(BC) == 2 or len(BC) == 1) and len(BC_o) == 1:
            BoundCells[BCell_from_cell[BC_o[0]]] = BC[0]
            BCell_from_cell[BC[0]] = BCell_from_cell[BC_o[0]]
            if BC_o[0] != BC[0]:
                BCell_from_cell[BC_o[0]] = -1
            if len(BC) == 2:
                BoundCells = np.append(BoundCells, np.array([BC[1]]), axis=0)
                BCell_from_cell[BC[1]] = len(BoundCells) - 1
        elif len(BC_o) == 2 and len(BC) == 1:  ##############
            # print(BC_o,primitive_boundary_conditions) #[0, 1] [1]
            # print(BoundCells,boundary_cell_from_cell) #[0 1 2 3] [0 1 2 3]
            BoundCells[BCell_from_cell[BC_o[0]]] = BC[0]  # [1 1 2 3] [0 1 2 3]
            BoundCells[BCell_from_cell[BC_o[1]]] = -1  # [1 -1 2 3] [0 1 2 3]
            BCell_from_cell[BC[0]] = BCell_from_cell[BC_o[0]]  # [1 -1 2 3] [0 0 2 3]
            if BC_o[0] != BC[0]:
                BCell_from_cell[BC_o[0]] = -1  # [1 -1 2 3] [-1 0 2 3]
            if BC_o[1] != BC[0]:
                BCell_from_cell[BC_o[1]] = -1
            pop_ind = find_index(BoundCells, -1)  # 1
            D = BoundCells[pop_ind + 1:]
            # print(BoundCells,boundary_cell_from_cell) #[1 -1 2 3] [-1  0  2  3]
            BCell_from_cell[D] -= 1
            BoundCells = np.delete(BoundCells, pop_ind)
            # print(D,pop_ind) #[ 2 3] 1
            # print(BoundCells,boundary_cell_from_cell) #[1 2 3] [-1 0  1  2]
        Changed = {"cells": chCells, "faces": chFaces}
        Normals, Normals_sign, Faces_Areas, Cells_Volumes, CellCentre = UpdateMeshProp(Changed, Nodes, Faces, Cells,
                                                                                       face_from_cell, cell_from_face,
                                                                                       Normals, Normals_sign,
                                                                                       Faces_Areas, Cells_Volumes,
                                                                                       CellCentre)

        RD["cells"], RD["NeighbourCells"], RD["faces"] = Cells, NeighbourCells, Faces
        RD["cell_from_face"], RD["face_from_cell"], RD[
            "cell_from_node"] = cell_from_face, face_from_cell, cell_from_node
        RD["normals"], RD["normals_signs"], RD["nodes"] = Normals, Normals_sign, Nodes
        RD["Faces_Areas"], RD["Cells_Volumes"], RD["CellCentre"] = Faces_Areas, Cells_Volumes, CellCentre
        RD["BoundCells"], RD["boundary_cell_from_cell"], RD["face_from_node"] = BoundCells, BCell_from_cell, face_from_node
        # print(RD)
        return RD
    else:
        return None


def UpdateMeshProp(Changed, Nodes, Faces, Cells, face_from_cell, cell_from_face, Normals, Normals_sign, Faces_Areas,
                   Cells_Volumes, CellCentre):
    for c in Changed["cells"]:
        CellCentre[c] = np.sum(Nodes[Cells[c]], axis=0) / 3
        v1 = Nodes[Cells[c][0]] - Nodes[Cells[c][1]]
        v2 = Nodes[Cells[c][2]] - Nodes[Cells[c][1]]
        Cells_Volumes[c] = (v2[0] * v1[1] - v1[0] * v2[1]) / 2
    for f in Changed["faces"]:
        Faces_Areas[f] = np.sum((Nodes[Faces[f][0]] - Nodes[Faces[f][1]]) ** 2) ** (1 / 2)
        Normals[f] = np.array(
            [Nodes[Faces[f][1]][1] - Nodes[Faces[f][0]][1], Nodes[Faces[f][0]][0] - Nodes[Faces[f][1]][0]])
        Normals[f] = Normals[f] / np.sum(Normals[f] ** 2) ** (1 / 2)
        v = CellCentre[cell_from_face[f][1]] - Nodes[Faces[f][0]]
        if v[0] * Normals[f][0] + v[1] * Normals[f][1] < 0:
            Normals[f] = -Normals[f]
    for c in Changed["cells"]:
        for j in range(3):
            if cell_from_face[face_from_cell[c][j]][1] == c:  # norm in
                Normals_sign[c][j] = -1
            else:
                Normals_sign[c][j] = 1
    return Normals, Normals_sign, Faces_Areas, Cells_Volumes, CellCentre


class SaveDialog(QDialog):
    def __init__(self, parent=None):
        super(SaveDialog, self).__init__(parent)
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)
        if self.parent().Mesh:
            self.SaveMesh = True
        else:
            self.SaveMesh = False
        self.SaveProject = True
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Save Settings", self)
        layout.addWidget(label)

        btn_selectPath = QPushButton("Select Directory", self)
        btn_selectPath.clicked.connect(self.openDirectoryDialog)
        layout.addWidget(btn_selectPath)
        layout.addWidget(QLabel("Directory"))
        self.line_ProjectPath = QLineEdit("")
        layout.addWidget(self.line_ProjectPath)

        self.checkBox1 = QCheckBox("Save Project", self)
        self.checkBox1.setChecked(self.SaveProject)
        self.checkBox1.stateChanged.connect(self.toggle_line_ProjectName)
        layout.addWidget(self.checkBox1)
        self.pn_label = QLabel("Project name")
        layout.addWidget(self.pn_label)
        self.line_ProjectName = QLineEdit("New Project")
        layout.addWidget(self.line_ProjectName)

        if self.SaveMesh:
            self.checkBox = QCheckBox("Save Mesh", self)
            self.checkBox.setChecked(self.SaveMesh)
            self.checkBox.stateChanged.connect(self.toggle_line_MeshName)
            layout.addWidget(self.checkBox)
            self.mn_label = QLabel("Mesh Name")
            layout.addWidget(self.mn_label)
            self.line_MeshName = QLineEdit("New Project Mesh")
            layout.addWidget(self.line_MeshName)

        btn_done = QPushButton("Save", self)
        btn_done.clicked.connect(self.SaveProjectFunc)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def toggle_line_MeshName(self, state):
        # print(self.SaveMesh,state)
        if state == 0:
            self.SaveMesh = False
            self.line_MeshName.hide()
            self.mn_label.hide()
        else:
            self.SaveMesh = True
            self.line_MeshName.show()
            self.mn_label.show()
        # print(self.SaveMesh,state)

    def toggle_line_ProjectName(self, state):
        if state == 0:
            self.SaveProject = False
            self.line_ProjectName.hide()
            self.pn_label.hide()
        else:
            self.SaveProject = True
            self.line_ProjectName.show()
            self.pn_label.show()

    def openDirectoryDialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        directory = QFileDialog.getExistingDirectory(self, "Select Project Directory", options=options)
        if directory:
            self.line_ProjectPath.setText(directory)
            # print(directory)

    def SaveProjectFunc(self):
        Path = self.line_ProjectPath.text()
        if Path != "":
            Path = Path + "/"
        if self.SaveMesh:
            MeshName = self.line_MeshName.text()
            MeshPath = Path + MeshName
        if self.SaveProject:
            ProjectName = self.line_ProjectName.text()
            ProjectPath = Path + ProjectName
            Project = {}
            Project["shapes"] = copy.deepcopy(self.parent().glWidget.shapes)
            MW = self.parent()
            TD = MW.read_table_data(MW.tableWidget)
            CP = MW.line_CavityPoints.text()
            AdPnts = MW.line_AdPnts.text()
            Nx = MW.line_Nx.text()
            Ny = MW.line_Ny.text()
            parK = MW.line_parK.text()
            parAttempts = MW.line_parAttempts.text()
            parBackground_dens = MW.line_parBackground_dens.text()
            parMax_dens = MW.line_parMax_dens.text()
            parMin_sample = MW.line_parMin_sample.text()
            parMax_sample = MW.line_parMax_sample.text()
            Project["RP"] = [TD, CP, AdPnts, Nx, Ny, parK, parAttempts, parBackground_dens, parMax_dens, parMin_sample,
                             parMax_sample]
            Project["DT"] = MW.read_table_data(MW.DensTableWidget)
            Project["BLT"] = MW.read_table_data(MW.BLtableWidget)
            Project["V"] = copy.deepcopy(self.parent().V)  # .tolist()
            Project["MaxIds"] = MW.glWidget.IDs
            Project["boundary_names"] = MW.B_Names
            Project["hasBL"] = MW.hasBL
            BLMeshTmp = {}
            for key in MW.BLMesh.keys():
                if key != "boundary_faces_groups":
                    BLMeshTmp[key] = MW.BLMesh[key].tolist()
                else:
                    tmp = []
                    for i in range(len(MW.BLMesh[key])):
                        try:
                            tmp.append(MW.BLMesh[key][i].tolist())
                        except:
                            tmp.append(MW.BLMesh[key][i])
                    BLMeshTmp[key] = tmp
            Project["BLMesh"] = BLMeshTmp
            # print(type(MW.BLBoundFacesGroups),type(MW.TriangBoundFacesGroups),type(MW.BLids),type(MW.VRaw),type(MW.BoundFacesGroupsRaw),type(list(MW.RoGrid)))
            # print(type(MW.BLBoundFacesGroups[0][0]),type(MW.TriangBoundFacesGroups[0]),type(MW.VRaw[0]),type(MW.BoundFacesGroupsRaw[0]),type(list(MW.RoGrid)[0]))
            Project["BLBoundFacesGroups"] = MW.BLBoundFacesGroups
            Project["TriangBoundFacesGroups"] = MW.TriangBoundFacesGroups
            Project["BLids"] = MW.BLids
            Project["VRaw"] = MW.VRaw
            Project["BoundFacesGroupsRaw"] = MW.BoundFacesGroupsRaw
            try:
                Project["RoGrid"] = MW.RoGrid.tolist()
            except:
                Project["RoGrid"] = MW.RoGrid
            try:
                Project["boundPoints"] = MW.boundPoints.tolist()
            except:
                Project["boundPoints"] = MW.boundPoints
            if len(self.parent().BoundFacesGroups) > 0:
                Project["boundary_faces_groups"] = [copy.deepcopy(self.parent().BoundFacesGroups[i]) for i in
                                               range(len(self.parent().BoundFacesGroups))]
            else:
                Project["boundary_faces_groups"] = []
            if len(self.parent().VFilled) > 0:
                Project["VFilled"] = copy.deepcopy(self.parent().VFilled).tolist()
            else:
                Project["VFilled"] = []
            if self.SaveMesh:
                Project["Mesh"] = MeshName + ".json"
            elif self.parent().MeshImported:
                Project["Mesh"] = self.parent().MeshImported
            else:
                Project["Mesh"] = ""
            try:
                with open(f'{ProjectPath}.prjct', 'w') as file:
                    json.dump(Project, file)
                if self.SaveMesh:
                    DT.ExportMeshJSON(self.parent().Mesh, file_name=MeshPath)
                self.accept()
            except Exception as err:
                print(f"Failed to save project due to error:{err}")
        elif self.SaveMesh:
            DT.ExportMeshJSON(self.parent().Mesh, file_name=MeshPath)
            self.accept()


class ImportDialog(QDialog):
    def __init__(self, parent=None):
        super(ImportDialog, self).__init__(parent)
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)
        self.initUI()
        self.MeshImp = False
        self.ProjectImp = True

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Import", self)
        layout.addWidget(label)

        self.checkBox = QCheckBox("Import Project", self)
        self.checkBox.setChecked(True)
        self.checkBox.stateChanged.connect(self.toggle_Import_Project)
        layout.addWidget(self.checkBox)

        self.btn_selectPathProject = QPushButton("Select Path", self)
        self.btn_selectPathProject.clicked.connect(self.openPathDialogProject)
        layout.addWidget(self.btn_selectPathProject)
        self.label_ProjectPath = QLabel("Project Path")
        layout.addWidget(self.label_ProjectPath)
        self.line_ProjectPath = QLineEdit("")
        layout.addWidget(self.line_ProjectPath)

        self.checkBox1 = QCheckBox("Import Mesh", self)
        self.checkBox1.setChecked(False)
        self.checkBox1.stateChanged.connect(self.toggle_Import_Mesh)
        layout.addWidget(self.checkBox1)

        self.btn_selectPathMesh = QPushButton("Select Path", self)
        self.btn_selectPathMesh.clicked.connect(self.openPathDialogMesh)
        self.btn_selectPathMesh.hide()
        layout.addWidget(self.btn_selectPathMesh)
        self.label_MeshPath = QLabel("Mesh Path")
        self.label_MeshPath.hide()
        layout.addWidget(self.label_MeshPath)
        self.line_MeshPath = QLineEdit("")
        self.line_MeshPath.hide()
        layout.addWidget(self.line_MeshPath)

        btn_done = QPushButton("Import", self)
        btn_done.clicked.connect(self.ImportAll)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def toggle_Import_Mesh(self, state):
        if state == 0:
            self.MeshImp = False
            self.line_MeshPath.hide()
            self.btn_selectPathMesh.hide()
            self.label_MeshPath.hide()
        else:
            self.MeshImp = True
            self.line_MeshPath.show()
            self.btn_selectPathMesh.show()
            self.label_MeshPath.show()

    def toggle_Import_Project(self, state):
        if state == 0:
            self.ProjectImp = False
            self.line_ProjectPath.hide()
            self.btn_selectPathProject.hide()
            self.label_ProjectPath.hide()
        else:
            self.ProjectImp = True
            self.line_ProjectPath.show()
            self.btn_selectPathProject.show()
            self.label_ProjectPath.show()

    def openPathDialogProject(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        fileName, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                  "Project Files (*.prjct);;All Files (*)", options=options)
        if fileName:
            self.line_ProjectPath.setText(fileName)

    def openPathDialogMesh(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        fileName, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                  "Mesh Files (*.json);;All Files (*)", options=options)
        if fileName:
            self.line_MeshPath.setText(fileName)

    def fill_table(self, table, data):
        table.setRowCount(len(data))
        for row_index, row_data in enumerate(data):
            for column_index, item in enumerate(row_data):
                table_item = QTableWidgetItem(str(item))
                table.setItem(row_index, column_index, table_item)

    def ImportAll(self):
        # print(self.MeshImp,self.ProjectImp)
        # print(self.line_MeshPath.text())
        # print(self.line_ProjectPath.text())
        if self.MeshImp or self.ProjectImp:
            # try:
            if self.ProjectImp:
                Project = self.ImportPrjctFile(self.line_ProjectPath.text())
            if self.MeshImp:
                self.parent().MeshImported = self.line_MeshPath.text()
            else:
                if self.ProjectImp:
                    self.parent().MeshImported = Project["Mesh"]
                else:
                    self.parent().MeshImported = ""
            #self.parent().MeshImported = ""
            if self.parent().MeshImported:
                if self.MeshImp:
                    tmp = self.parent().MeshImported
                else:
                    tmp = self.parent().MeshImported
                    if self.parent().MeshImported.rfind('/') == -1:
                        i = self.line_ProjectPath.text().rfind('/')
                        tmp = self.line_ProjectPath.text()[:i + 1] + tmp
                Mesh = self.ImportMeshFile(tmp)
                self.parent().Mesh = Mesh
            if self.ProjectImp:
                MW = self.parent()
                try:
                    MW.hasBL = Project["hasBL"]
                    BLMeshTmp = {}
                    for key in Project["BLMesh"].keys():
                        if key != "boundary_faces_groups":
                            BLMeshTmp[key] = np.array(Project["BLMesh"][key])
                        else:
                            BLMeshTmp[key] = Project["BLMesh"][key]
                    MW.BLMesh = BLMeshTmp
                    MW.BLBoundFacesGroups = Project["BLBoundFacesGroups"]
                    MW.TriangBoundFacesGroups = Project["TriangBoundFacesGroups"]
                    MW.BLids = Project["BLids"]
                    MW.VRaw = Project["VRaw"]
                    MW.BoundFacesGroupsRaw = Project["BoundFacesGroupsRaw"]
                    MW.RoGrid = np.array(Project["RoGrid"])
                    self.fill_table(MW.BLtableWidget, Project["BLT"])
                    MW.boundPoints = np.array(Project["boundPoints"], np.float32)
                except:
                    pass
                try:
                    MW.B_Names = Project["boundary_names"]
                    self.fill_table(MW.DensTableWidget, Project["DT"])
                except:
                    pass
                MW.BoundFacesGroups = Project["boundary_faces_groups"]
                self.fill_table(MW.tableWidget, Project["RP"][0])
                MW.line_CavityPoints.setText(Project["RP"][1])
                MW.line_AdPnts.setText(Project["RP"][2])
                MW.line_Nx.setText(Project["RP"][3])
                MW.line_Ny.setText(Project["RP"][4])
                MW.line_parK.setText(Project["RP"][5])
                MW.line_parAttempts.setText(Project["RP"][6])
                MW.line_parBackground_dens.setText(Project["RP"][7])
                MW.line_parMax_dens.setText(Project["RP"][8])
                try:
                    MW.line_parMin_sample.setText(Project["RP"][9])
                    MW.line_parMax_sample.setText(Project["RP"][10])
                except:
                    pass
                self.parent().V = Project["V"]
                self.parent().VFilled = Project["VFilled"]
                shapes = {}
                for shape in Project["shapes"]:
                    if shape["id"] != "axisX" and shape["id"] != "axisY":
                        if self.parent().MeshImported or shape["id"] != "Mesh":
                            sh = shape.copy()
                            sh["children"] = []
                            shapes[shape["id"]] = sh
                ExistShapes = ["axisX", "axisY", "root"]
                self.save_shapes(shapes, ExistShapes, ids=None)
                MW.glWidget.IDs = Project["MaxIds"]
            else:
                shapes = {"Mesh": {"name": "Mesh", "id": "Mesh", "type": "Mesh", "color": [1, 0, 0], "children": [],
                                   "parent": "root"}}
                ExistShapes = ["axisX", "axisY", "root"]
                self.save_shapes(shapes, ExistShapes, ids=None, d=False)
            self.accept()
            # except Exception as err:
            #     print(f"Failed to import due to error:{err}")

    def save_shapes(self, shapes, ExistShapes, ids=None, d=True):
        if d:
            while len(self.parent().glWidget.shapes) > 2:
                for i in range(len(self.parent().glWidget.shapes)):
                    if self.parent().glWidget.shapes[i]["id"] != "axisX" and self.parent().glWidget.shapes[i][
                        "id"] != "axisY":
                        id = self.parent().glWidget.shapes[i]["id"]
                        obj = self.parent().find_item_by_id(id)
                        self.parent().del_from_tree(obj, id)
                        break
        if ids is None:
            ids = shapes.keys()
        while shapes:
            for id in shapes.keys():
                if shapes[id]["parent"] in ExistShapes:
                    self.parent().glWidget.current_shape = shapes[id]
                    self.parent().save_shape()
                    ExistShapes.append(id)
                    shapes.pop(id)
                    break

    def ImportPrjctFile(self, file):
        Project = {}
        with open(file, 'r') as json_file:
            Project = json.load(json_file)
            Project["VFilled"] = np.array(Project["VFilled"])
        return Project

    def ImportMeshFile(self, file):
        Mesh = {}
        with open(file, 'r') as json_file:
            Mesh = json.load(json_file)
            for key in Mesh.keys():
                try:
                    Mesh[key] = np.array(Mesh[key])
                except:
                    pass
                if key == "boundary_faces_groups" or key == "Cell_to_Node_Interpolants":
                    Mesh[key] = [np.array(Mesh[key][i]) for i in range(len(Mesh[key]))]
        return Mesh


class SelectionDialog(QDialog):
    def __init__(self, parent=None):
        super(SelectionDialog, self).__init__(parent)

        self.setModal(True)

        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)

        self.initUI()
        self.Mmin = ""
        self.Mmax = ""
        self.Low = ""
        self.Top = ""
        self.StatType = ""
        self.MeshType = ""

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Selection Settings", self)
        layout.addWidget(label)
        layout.addWidget(QLabel("Metric"))
        self.data_type_box = QComboBox(self)
        self.data_type_box.addItem("Volumes")
        self.data_type_box.addItem("Aspect ratio")
        self.data_type_box.addItem("Volume ratio")
        self.data_type_box.addItem("Edge ratio")
        self.data_type_box.addItem("Max angle")
        self.data_type_box.addItem("Skewness")
        self.data_type_box.addItem("Element quality")
        self.data_type_box.addItem("Orthogonal quality")
        layout.addWidget(self.data_type_box)

        layout.addWidget(QLabel("Cell type"))
        self.mesh_type_box = QComboBox(self)
        if self.parent().Mesh["is_mixed_mesh"]:
            self.mesh_type_box.addItem("All")
        self.mesh_type_box.addItem("Tri")
        if self.parent().Mesh["is_mixed_mesh"]:
            self.mesh_type_box.addItem("Quad")
        layout.addWidget(self.mesh_type_box)

        layout.addWidget(QLabel("% Selection"))
        layout.addWidget(QLabel("Top %"))
        self.line_Top = QLineEdit("")
        layout.addWidget(self.line_Top)
        layout.addWidget(QLabel("Low %"))
        self.line_Low = QLineEdit("")
        layout.addWidget(self.line_Low)

        layout.addWidget(QLabel("Range Selection"))
        layout.addWidget(QLabel("Min value"))
        self.line_Mmin = QLineEdit("")
        layout.addWidget(self.line_Mmin)
        layout.addWidget(QLabel("Max value"))
        self.line_Mmax = QLineEdit("")
        layout.addWidget(self.line_Mmax)

        btn_done = QPushButton("Generate", self)
        btn_done.clicked.connect(self.MakeSel)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def MakeSel(self):
        index = self.data_type_box.currentIndex()
        if self.data_type_box.itemText(index) == "Volumes":
            self.StatType = "Vol"
        elif self.data_type_box.itemText(index) == "Aspect ratio":
            self.StatType = "AR"
        elif self.data_type_box.itemText(index) == "Volume ratio":
            self.StatType = "VR"
        elif self.data_type_box.itemText(index) == "Edge ratio":
            self.StatType = "ER"
        elif self.data_type_box.itemText(index) == "Max angle":
            self.StatType = "MA"
        elif self.data_type_box.itemText(index) == "Skewness":
            self.StatType = "SK"
        elif self.data_type_box.itemText(index) == "Element quality":
            self.StatType = "EQ"
        elif self.data_type_box.itemText(index) == "Orthogonal quality":
            self.StatType = "OQ"

        index = self.mesh_type_box.currentIndex()
        if self.mesh_type_box.itemText(index) == "All":
            self.MeshType = "All"
        elif self.mesh_type_box.itemText(index) == "Tri":
            self.MeshType = "Tri"
        elif self.mesh_type_box.itemText(index) == "Quad":
            self.MeshType = "Quad"
        if self.is_number(self.line_Mmin.text()):
            self.Mmin = float(self.line_Mmin.text())
        else:
            self.Mmin = -1
        if self.is_number(self.line_Mmax.text()):
            self.Mmax = float(self.line_Mmax.text())
        else:
            self.Mmax = -1
        if self.is_number(self.line_Top.text()):
            self.Top = float(self.line_Top.text())
            if self.Top > 100:
                self.Top = 100
            elif self.Top < 0:
                self.Top = 0
        else:
            self.Top = -1
        if self.is_number(self.line_Low.text()):
            self.Low = float(self.line_Low.text())
            if self.Low > 100:
                self.Low = 100
            elif self.Low < 0:
                self.Low = 0
        else:
            self.Low = -1
        if self.Mmin != -1 or self.Mmax != -1 or self.Top != -1 or self.Low != -1:
            self.parent().glWidget.AddSelection(self.StatType, self.MeshType, self.Mmin, self.Mmax, self.Low, self.Top)
            self.accept()

    def is_number(self, s):
        try:
            float(s)
            return True
        except:
            return False


def round_to_n(x, n):
    n = int(n) - 1
    if abs(x) > 0.0000000001:
        x_new = round(x, n - int(math.floor(math.log10(abs(x)))))
        if abs(x_new - int(x_new)) < 0.000000000000001:
            x_new = int(x_new)
    else:
        x_new = 0.0
    return x_new


class StatGLWidget(QGLWidget):
    def __init__(self, parent=None):
        super(StatGLWidget, self).__init__(parent)
        #glutInit()
        w = 800
        h = 100
        self.setMinimumSize(w, h)
        self.setMouseTracking(True)
        self.render_queue = {}
        self.shapes = {"axisX": {"name": "AxisX", "type": "axisX"}, "axisY": {"name": "AxisY", "type": "axisY"}}
        self.mode = '1'
        self.YStrech = 2
        self.zoom_scale = 1.0
        self.VP_zero = [0, 0]
        self.displaymode = "Num"
        self.aspect = w / h / self.YStrech
        self.N = 10
        self.displaymodeMesh = "All"
        self.TextRenderer = None
        self.texts = []
        self.text_colors = []
        self.text_positions = []
        self.text_sizes = []
        self.text_rots = []

    def add_text(self, pos, text, color, size, rot=None):
        if isinstance(text, list):
            self.texts.extend(text)
            self.text_colors.extend(color)
            self.text_positions.extend(pos)
            self.text_sizes.extend(size)
            if rot:
                self.text_rots.extend(rot)
            else:
                self.text_rots.extend([0] * len(text))
        else:
            self.texts.append(text)
            self.text_colors.append(color)
            self.text_positions.append(pos)
            self.text_sizes.append(size)
            if rot:
                self.text_rots.append(rot)
            else:
                self.text_rots.append(0)

    # def renderText(self, x, y, text, color, font='Helvetica', size=12):
    #     self.makeCurrent()
    #     glColor3f(color[0], color[1], color[2])
    #     glRasterPos2f(x, y)
    #     font_style = GLUT_BITMAP_9_BY_15
    #
    #     if font == 'Times Roman' and size == 10:
    #         font_style = GLUT_BITMAP_TIMES_ROMAN_10
    #     elif font == 'Times Roman' and size == 24:
    #         font_style = GLUT_BITMAP_TIMES_ROMAN_24
    #     elif font == 'Helvetica' and size == 12:
    #         font_style = GLUT_BITMAP_HELVETICA_12
    #     elif font == 'Helvetica' and size == 18:
    #         font_style = GLUT_BITMAP_HELVETICA_18
    #
    #     for ch in text:
    #         glutBitmapCharacter(font_style, ctypes.c_int(ord(ch)))

    def mouseMoveEvent(self, event):
        self.makeCurrent()
        x, y = self.transformPosition(event.pos())
        N = round(np.log(self.zoom_scale) / np.log(10)) + 3
        if N < 0:
            N = 0
        x = round(x, N)
        y = round(y, N)
        # self.statusBar.showMessage(f"Mouse Position: ({x}, {y}) Mode: {self.mode} Scale: x{round(self.zoom_scale,3)}")

    def wheelEvent(self, event):
        self.makeCurrent()
        num_degrees = event.angleDelta() / 8
        Xz, Yz = self.transformPosition(event.pos())
        num_steps = num_degrees.y() / 15
        dz = 1
        if num_steps > 0:
            dz = 1 / 1.1
        else:
            dz = 1.1
        self.VP_zero[0] = Xz + (self.VP_zero[0] - Xz) / dz
        self.VP_zero[1] = Yz + (self.VP_zero[1] - Yz) / dz
        self.zoom_scale = self.zoom_scale * dz
        self.update_projection_matrix()
        self.update()

    def initializeGL(self):
        self.makeCurrent()
        print(f"1 Initializing OpenGL for {self.__class__.__name__}")
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_POINT_SMOOTH)
        self.TextRenderer = TextRenderer(font_size=48, size_factor=1 / 48)

    def update_projection_matrix(self):
        self.makeCurrent()
        w = self.width()
        h = self.height()
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = w / h / self.YStrech
        self.aspect = aspect
        glOrtho(self.VP_zero[0], self.VP_zero[0] + 1 / self.zoom_scale, self.VP_zero[1],
                self.VP_zero[1] + 1 / aspect / self.zoom_scale, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        self.upadate_render_queue(ids=["axisX"])
        self.upadate_render_queue(ids=["axisY"])

        mat, sx, sy = self.get_projection_mat_text()
        self.TextRenderer.change_projection(mat)
        self.TextRenderer.change_pixelToWorld(sx, sy)


    def get_projection_mat_text(self):
        left = self.VP_zero[0]
        right = left + 1 / self.zoom_scale
        bottom = self.VP_zero[1]
        top = bottom + 1 / (self.aspect * self.zoom_scale)
        far = 1
        near = -1

        tx = -(right + left) / (right - left)
        ty = -(top + bottom) / (top - bottom)
        tz = -(far + near) / (far - near)

        w = self.width()
        h = self.height()
        sx = (right - left) / w
        sy = -(top - bottom) / h
        mat = np.array([
            [2 / (right - left), 0, 0, 0],
            [0, 2 / (top - bottom), 0, 0],
            [0, 0, -2 / (far - near), 0],
            [tx, ty, tz, 1]
        ], dtype=np.float32)

        return mat, sx, sy

    def resizeGL(self, w, h):
        self.makeCurrent()
        self.update_projection_matrix()

    def paintGL(self):
        self.makeCurrent()
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        for k in self.render_queue.keys():
            color = self.render_queue[k]["color"]
            points = self.render_queue[k]["points"]
            faces = self.render_queue[k]["faces"]
            points_vbo, points_vbo_L = self.render_queue[k]["points_vbo"]
            faces_vbo, faces_vbo_L = self.render_queue[k]["faces_vbo"]
            Rect = self.render_queue[k]["Rect"]
            for r in Rect:
                self.drawFilledRectangle(r[0], r[1])
            glColor3f(color[0], color[1], color[2])
            glBegin(GL_LINE_STRIP)
            if k == "axisX" or k == "axisY":
                for x, y in faces:
                    glVertex3f(x, y, -0.5)
            else:
                for x, y in faces:
                    glVertex2f(x, y)
            glEnd()

            if not (faces_vbo is None):
                glEnableClientState(GL_VERTEX_ARRAY)
                glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
                glVertexPointer(2, GL_FLOAT, 0, None)
                glDrawArrays(GL_LINES, 0, faces_vbo_L)
                glDisableClientState(GL_VERTEX_ARRAY)
                glBindBuffer(GL_ARRAY_BUFFER, 0)

            glPointSize(5)  # Установка размера точек
            glBegin(GL_POINTS)
            for x, y in points:
                glVertex2f(x, y)
            glEnd()
            if not (points_vbo is None):
                glEnableClientState(GL_VERTEX_ARRAY)
                glBindBuffer(GL_ARRAY_BUFFER, points_vbo)
                glVertexPointer(2, GL_FLOAT, 0, None)
                glDrawArrays(GL_POINTS, 0, points_vbo_L)
                glDisableClientState(GL_VERTEX_ARRAY)
                glBindBuffer(GL_ARRAY_BUFFER, 0)
            if "text" in self.render_queue[k].keys():
                text = self.render_queue[k]["text"]
                for i in range(len(text)):
                    pos = [text[i][0][0], text[i][0][1], 0]
                    self.add_text(pos, text[i][1], text[i][2], text[i][4])

        self.TextRenderer.render(self.texts, self.text_colors, self.text_positions, self.text_sizes,
                                 self.text_rots)
        self.texts = []
        self.text_colors = []
        self.text_positions = []
        self.text_sizes = []
        self.text_rots = []

    def mousePressEvent(self, event):
        self.makeCurrent()
        x, y = self.transformPosition(event.pos())
        # print(x,y)
        if self.mode == '':
            pass
        self.update()

    def transformPosition(self, point):
        self.makeCurrent()
        size = self.size()
        x = point.x()
        y = point.y()
        h = size.height()
        w = size.width()
        asp = w / h / self.YStrech
        glX = self.VP_zero[0] + (x / size.width()) / self.zoom_scale
        glY = self.VP_zero[1] + (1 - y / size.height()) / asp / self.zoom_scale
        return (glX, glY)

    def drawFilledRectangle(self, rect, color):
        self.makeCurrent()
        glBegin(GL_TRIANGLES)
        glColor3f(color[0], color[1], color[2])
        glVertex2f(rect[0][0], rect[0][1])
        glVertex2f(rect[0][0], rect[1][1])
        glVertex2f(rect[1][0], rect[1][1])
        glVertex2f(rect[0][0], rect[0][1])
        glVertex2f(rect[1][0], rect[0][1])
        glVertex2f(rect[1][0], rect[1][1])
        glEnd()

    def draw_line(self, obj):
        self.makeCurrent()
        points = obj["points"]
        faces = copy.deepcopy(points)
        return points, faces

    def draw_param_line(self, obj):
        self.makeCurrent()
        segments = 300
        xfunc = eval(f"lambda t: np.float32({obj['xfunc']})")
        yfunc = eval(f"lambda t: np.float32({obj['yfunc']})")
        t1 = obj["t1"]
        t2 = obj["t2"]
        points = [[xfunc(t1), yfunc(t1)], [xfunc(t2), yfunc(t2)]]
        faces = []
        for i in range(segments):
            t = t1 + (t2 - t1) * i / (segments - 1)
            x, y = xfunc(t), yfunc(t)
            faces.append([x, y])
        return points, faces

    def draw_rectangle(self, obj):
        self.makeCurrent()
        p1 = obj["corner1"]
        p3 = obj["corner2"]
        p2 = [p1[0], p3[1]]
        p4 = [p3[0], p1[1]]
        points = [p1, p2, p3, p4]
        faces = [p1, p2, p3, p4, p1]
        return points, faces

    def GenerateStatisticsRaw(self, StatType, MeshType="Tri"):
        self.makeCurrent()
        # print(StatType)
        Mesh = self.window().Mesh
        if StatType == "Vol":
            if MeshType == "All":
                Vols = Mesh["Cells_Volumes"]
            elif MeshType == "Tri":
                if Mesh["is_mixed_mesh"]:
                    Vols = Mesh["Cells_Volumes"][np.where(Mesh["nface_of_cell"] == 3)[0]]
                else:
                    Vols = Mesh["Cells_Volumes"]
            elif MeshType == "Quad":
                if Mesh["is_mixed_mesh"]:
                    Vols = Mesh["Cells_Volumes"][np.where(Mesh["nface_of_cell"] == 4)[0]]
                else:
                    Vols = np.array([-1, -2], np.float32)
        elif StatType == "Len":
            if MeshType == "All":
                Vols = Mesh["Faces_Areas"]
            elif MeshType == "Tri":
                if Mesh["is_mixed_mesh"]:
                    Vols = []
                    for i in range(len(Mesh["Faces_Areas"])):
                        C = Mesh["cell_from_face"][i]
                        for c in C:
                            if Mesh["nface_of_cell"][c] == 3:
                                Vols.append(Mesh["Faces_Areas"][i])
                                break
                else:
                    Vols = Mesh["Faces_Areas"]
            elif MeshType == "Quad":
                if Mesh["is_mixed_mesh"]:
                    Vols = []
                    for i in range(len(Mesh["Faces_Areas"])):
                        C = Mesh["cell_from_face"][i]
                        for c in C:
                            if Mesh["nface_of_cell"][c] == 4:
                                Vols.append(Mesh["Faces_Areas"][i])
                                break
                else:
                    Vols = np.array([-1, -2], np.float32)
        elif StatType == "ER":
            Vols = []
            if MeshType == "All":
                Lens = np.array(Mesh["Faces_Areas"])
                if Mesh["is_mixed_mesh"]:
                    for i in range(len(Mesh["face_from_cell"])):
                        L = Lens[Mesh["face_from_cell"][i][:Mesh["nface_of_cell"][i]]]
                        Vols.append(max(L) / min(L))
                else:
                    for i in range(len(Mesh["face_from_cell"])):
                        L = Lens[Mesh["face_from_cell"][i]]
                        Vols.append(max(L) / min(L))
            elif MeshType == "Tri":
                if Mesh["is_mixed_mesh"]:
                    tri = np.where(Mesh["nface_of_cell"] == 3)[0]
                    Lens = np.array(Mesh["Faces_Areas"])
                    for i in range(len(tri)):
                        L = Lens[Mesh["face_from_cell"][tri[i]][:3]]
                        Vols.append(max(L) / min(L))
                else:
                    Lens = np.array(Mesh["Faces_Areas"])
                    for i in range(len(Mesh["face_from_cell"])):
                        L = Lens[Mesh["face_from_cell"][i]]
                        Vols.append(max(L) / min(L))
            elif MeshType == "Quad":
                if Mesh["is_mixed_mesh"]:
                    quad = np.where(Mesh["nface_of_cell"] == 4)[0]
                    Lens = np.array(Mesh["Faces_Areas"])
                    for i in range(len(quad)):
                        L = Lens[Mesh["face_from_cell"][quad[i]]]
                        Vols.append(max(L) / min(L))
                else:
                    Vols = np.array([-1, -2], np.float32)
        elif StatType == "VR":
            Vols = []
            Volumes = np.array(Mesh["Cells_Volumes"])
            if (Mesh["is_mixed_mesh"] and MeshType == "All") or (
                    not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri")):
                for i in range(len(Mesh["NeighbourCells"])):
                    V = Volumes[i]
                    tmp = 1
                    for c in Mesh["NeighbourCells"][i]:
                        if c != -10:
                            tmp1 = max(V, Volumes[c]) / min(V, Volumes[c])
                            if tmp1 > tmp:
                                tmp = tmp1
                    Vols.append(tmp)
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"]:
                n = 3
                if MeshType == "Quad":
                    n = 4
                for i in range(len(Mesh["NeighbourCells"])):
                    if Mesh["nface_of_cell"][i] == n:
                        V = Volumes[i]
                        tmp = -1
                        for c in Mesh["NeighbourCells"][i]:
                            if c != -10:
                                if Mesh["nface_of_cell"][c] == n:
                                    tmp1 = max(V, Volumes[c]) / min(V, Volumes[c])
                                    if tmp1 > tmp:
                                        tmp = tmp1
                        if tmp != -1:
                            Vols.append(tmp)
        elif StatType == "AR":
            Vols = []
            Lens = np.array(Mesh["Faces_Areas"])
            if not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri"):
                for i in range(len(Mesh["face_from_cell"])):
                    L = Lens[Mesh["face_from_cell"][i]]
                    s = np.sum(L) / 2
                    Vols.append(L[0] * L[1] * L[2] / (8 * (s - L[0]) * (s - L[1]) * (s - L[2])))
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"] and MeshType == "Tri":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        s = np.sum(L) / 2
                        Vols.append(L[0] * L[1] * L[2] / (8 * (s - L[0]) * (s - L[1]) * (s - L[2])))
            elif Mesh["is_mixed_mesh"] and MeshType == "Quad":
                for i in range(len(Mesh["cells"])):
                    if Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        mp11 = (N[0] + N[1]) / 2
                        mp21 = (N[1] + N[2]) / 2
                        mp12 = (N[2] + N[3]) / 2
                        mp22 = (N[3] + N[0]) / 2
                        r1 = mp11 - mp12
                        r2 = mp21 - mp22
                        d1 = np.sum(r1 ** 2) ** (1 / 2)
                        d2 = np.sum(r2 ** 2) ** (1 / 2)
                        p = r1[0] * r2[1] - r1[1] * r2[0]
                        ar = max(max(d1, abs(p) / d1) / min(d1, abs(p) / d1),
                                 max(d2, abs(p) / d2) / min(d2, abs(p) / d2))
                        Vols.append(ar)
            elif Mesh["is_mixed_mesh"] and MeshType == "All":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        s = np.sum(L) / 2
                        Vols.append(L[0] * L[1] * L[2] / (8 * (s - L[0]) * (s - L[1]) * (s - L[2])))
                    elif Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        mp11 = (N[0] + N[1]) / 2
                        mp21 = (N[1] + N[2]) / 2
                        mp12 = (N[2] + N[3]) / 2
                        mp22 = (N[3] + N[0]) / 2
                        r1 = mp11 - mp12
                        r2 = mp21 - mp22
                        d1 = np.sum(r1 ** 2) ** (1 / 2)
                        d2 = np.sum(r2 ** 2) ** (1 / 2)
                        p = r1[0] * r2[1] - r1[1] * r2[0]
                        ar = max(max(d1, abs(p) / d1) / min(d1, abs(p) / d1),
                                 max(d2, abs(p) / d2) / min(d2, abs(p) / d2))
                        Vols.append(ar)
        elif StatType == "MA":  # max angle
            Vols = []
            Lens = np.array(Mesh["Faces_Areas"])
            if Mesh["is_mixed_mesh"] and MeshType == "All":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i]]
                        Angles = []
                        for i in range(3):
                            c = -(L[i] ** 2 - L[(i + 1) % 3] ** 2 - L[(i + 2) % 3] ** 2) / (
                                        2 * L[(i + 1) % 3] * L[(i + 2) % 3])
                            Angles.append(np.arccos(c) / np.pi * 180)
                        Vols.append(max(Angles))
                    elif Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        Angles = []
                        for i in range(4):
                            r1 = N[(i) % 4] - N[(1 + i) % 4]
                            r2 = N[(i + 2) % 4] - N[(1 + i) % 4]
                            c = (r1[0] * r2[0] + r1[1] * r2[1]) / (np.sum(r1 ** 2) * np.sum(r2 ** 2)) ** (1 / 2)
                            Angles.append(np.arccos(c) / np.pi * 180)
                        Vols.append(max(Angles))
            elif not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri"):
                for i in range(len(Mesh["face_from_cell"])):
                    L = Lens[Mesh["face_from_cell"][i]]
                    Angles = []
                    for i in range(Mesh["nface_of_cell"][i]):
                        c = -(L[i] ** 2 - L[(i + 1) % 3] ** 2 - L[(i + 2) % 3] ** 2) / (
                                    2 * L[(i + 1) % 3] * L[(i + 2) % 3])
                        Angles.append(np.arccos(c) / np.pi * 180)
                    Vols.append(max(Angles))
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"] and MeshType == "Tri":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i]]
                        Angles = []
                        for i in range(3):
                            c = -(L[i] ** 2 - L[(i + 1) % 3] ** 2 - L[(i + 2) % 3] ** 2) / (
                                        2 * L[(i + 1) % 3] * L[(i + 2) % 3])
                            Angles.append(np.arccos(c) / np.pi * 180)
                        Vols.append(max(Angles))
            elif Mesh["is_mixed_mesh"] and MeshType == "Quad":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        Angles = []
                        for i in range(4):
                            r1 = N[(i) % 4] - N[(1 + i) % 4]
                            r2 = N[(i + 2) % 4] - N[(1 + i) % 4]
                            c = (r1[0] * r2[0] + r1[1] * r2[1]) / (np.sum(r1 ** 2) * np.sum(r2 ** 2)) ** (1 / 2)
                            Angles.append(np.arccos(c) / np.pi * 180)
                        Vols.append(max(Angles))
                Vols[0] -= 0.1
        elif StatType == "SK":  # skewness
            Vols = []
            if not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri"):
                Lens = np.array(Mesh["Faces_Areas"])
                for i in range(len(Mesh["face_from_cell"])):
                    L = Lens[Mesh["face_from_cell"][i]]
                    V = Mesh["Cells_Volumes"][i]
                    Ve = 3 * 3 ** (1 / 2) / 64 * (L[0] * L[1] * L[2] / V) ** 2
                    skew = abs(Ve - V) / Ve
                    Vols.append(skew)
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"] and MeshType == "Tri":
                Lens = np.array(Mesh["Faces_Areas"])
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        V = Mesh["Cells_Volumes"][i]
                        Ve = 3 * 3 ** (1 / 2) / 64 * (L[0] * L[1] * L[2] / V) ** 2
                        skew = abs(Ve - V) / Ve
                        Vols.append(skew)
            elif Mesh["is_mixed_mesh"] and MeshType == "Quad":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        Angles = []
                        for i in range(4):
                            r1 = N[(i) % 4] - N[(1 + i) % 4]
                            r2 = N[(i + 2) % 4] - N[(1 + i) % 4]
                            c = (r1[0] * r2[0] + r1[1] * r2[1]) / (np.sum(r1 ** 2) * np.sum(r2 ** 2)) ** (1 / 2)
                            Angles.append(np.arccos(c) / np.pi * 180)
                        skew = max(max(Angles) / 90 - 1, 1 - min(Angles) / 90)
                        Vols.append(skew)
                Vols[np.argmin(Vols)] -= 0.01
            elif Mesh["is_mixed_mesh"] and MeshType == "All":
                Lens = np.array(Mesh["Faces_Areas"])
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        V = Mesh["Cells_Volumes"][i]
                        Ve = 3 * 3 ** (1 / 2) / 64 * (L[0] * L[1] * L[2] / V) ** 2
                        skew = abs(Ve - V) / Ve
                        Vols.append(skew)
                    elif Mesh["nface_of_cell"][i] == 4:
                        N = Mesh["nodes"][Mesh["cells"][i]]
                        Angles = []
                        for i in range(4):
                            r1 = N[(i) % 4] - N[(1 + i) % 4]
                            r2 = N[(i + 2) % 4] - N[(1 + i) % 4]
                            c = (r1[0] * r2[0] + r1[1] * r2[1]) / (np.sum(r1 ** 2) * np.sum(r2 ** 2)) ** (1 / 2)
                            Angles.append(np.arccos(c) / np.pi * 180)
                        skew = max(max(Angles) / 90 - 1, 1 - min(Angles) / 90)
                        Vols.append(skew)
        elif StatType == "EQ":  # Element Quality
            Vols = []
            Lens = np.array(Mesh["Faces_Areas"])
            if not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri"):
                for i in range(len(Mesh["face_from_cell"])):
                    L = Lens[Mesh["face_from_cell"][i]]
                    V = Mesh["Cells_Volumes"][i]
                    Q = 4 * 3 ** (1 / 2) * V / np.sum(L ** 2)
                    Vols.append(Q)
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"] and MeshType == "Tri":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        V = Mesh["Cells_Volumes"][i]
                        Q = 4 * 3 ** (1 / 2) * V / np.sum(L ** 2)
                        Vols.append(Q)
            elif Mesh["is_mixed_mesh"] and MeshType == "Quad":
                for i in range(len(Mesh["face_from_cell"])):
                    if Mesh["nface_of_cell"][i] == 4:
                        L = Lens[Mesh["face_from_cell"][i][:4]]
                        V = Mesh["Cells_Volumes"][i]
                        Q = 4 * V / np.sum(L ** 2)
                        Vols.append(Q)
            elif Mesh["is_mixed_mesh"] and MeshType == "All":
                for i in range(len(Mesh["face_from_cell"])):
                    V = Mesh["Cells_Volumes"][i]
                    if Mesh["nface_of_cell"][i] == 3:
                        L = Lens[Mesh["face_from_cell"][i][:3]]
                        Q = 4 * 3 ** (1 / 2) * V / np.sum(L ** 2)
                    elif Mesh["nface_of_cell"][i] == 4:
                        L = Lens[Mesh["face_from_cell"][i][:4]]
                        Q = 4 * V / np.sum(L ** 2)
                    Vols.append(Q)
        elif StatType == "OQ":  # Orthogonal Quality
            Vols = []
            if not (Mesh["is_mixed_mesh"]) and (MeshType == "All" or MeshType == "Tri"):
                n = 3
                for i in range(len(Mesh["cells"])):
                    C = Mesh["CellCentre"][i]
                    Nodes = Mesh["nodes"][Mesh["cells"][i][:n]]
                    f = []
                    for j in range(n):
                        f.append((Nodes[j] + Nodes[(j + 1) % n]) / 2 - C)
                    f = np.array(f)

                    Norm = Mesh["normals"][Mesh["face_from_cell"][i][:n]]
                    Q = []
                    for j in range(n):
                        if Mesh["NeighbourCells"][i][j] != -10:
                            c = Mesh["CellCentre"][Mesh["NeighbourCells"][i][j]] - C
                            q = abs(np.sum(c * Norm[j])) / np.sum(c ** 2) ** (1 / 2)
                            Q.append(q)
                    for j in range(n):
                        q = abs(np.sum(f[j] * Norm[j])) / np.sum(f[j] ** 2) ** (1 / 2)
                        Q.append(q)
                    Vols.append(min(Q))
            elif not (Mesh["is_mixed_mesh"]) and MeshType == "Quad":
                Vols = np.array([-1, -2], np.float32)
            elif Mesh["is_mixed_mesh"] and MeshType == "Tri":
                n = 3
                for i in range(len(Mesh["cells"])):
                    if Mesh["nface_of_cell"][i] == 3:
                        C = Mesh["CellCentre"][i]
                        Nodes = Mesh["nodes"][Mesh["cells"][i][:n]]
                        f = []
                        for j in range(n):
                            f.append((Nodes[j] + Nodes[(j + 1) % n]) / 2 - C)
                        f = np.array(f)

                        Norm = Mesh["normals"][Mesh["face_from_cell"][i][:n]]
                        Q = []
                        for j in range(n):
                            if Mesh["NeighbourCells"][i][j] != -10:
                                c = Mesh["CellCentre"][Mesh["NeighbourCells"][i][j]] - C
                                q = abs(np.sum(c * Norm[j])) / np.sum(c ** 2) ** (1 / 2)
                                Q.append(q)
                        for j in range(n):
                            q = abs(np.sum(f[j] * Norm[j])) / np.sum(f[j] ** 2) ** (1 / 2)
                            Q.append(q)
                        Vols.append(min(Q))
            elif Mesh["is_mixed_mesh"] and MeshType == "Quad":
                n = 4
                for i in range(len(Mesh["cells"])):
                    if Mesh["nface_of_cell"][i] == 4:
                        C = Mesh["CellCentre"][i]
                        Nodes = Mesh["nodes"][Mesh["cells"][i][:n]]
                        f = []
                        for j in range(n):
                            f.append((Nodes[j] + Nodes[(j + 1) % n]) / 2 - C)
                        f = np.array(f)

                        Norm = Mesh["normals"][Mesh["face_from_cell"][i][:n]]
                        Q = []
                        for j in range(n):
                            if Mesh["NeighbourCells"][i][j] != -10:
                                c = Mesh["CellCentre"][Mesh["NeighbourCells"][i][j]] - C
                                q = abs(np.sum(c * Norm[j])) / np.sum(c ** 2) ** (1 / 2)
                                Q.append(q)
                        for j in range(n):
                            q = abs(np.sum(f[j] * Norm[j])) / np.sum(f[j] ** 2) ** (1 / 2)
                            Q.append(q)
                        Vols.append(min(Q))
            elif Mesh["is_mixed_mesh"] and MeshType == "All":
                for i in range(len(Mesh["cells"])):
                    n = 3
                    if Mesh["nface_of_cell"][i] == 4:
                        n = 4
                    C = Mesh["CellCentre"][i]
                    Nodes = Mesh["nodes"][Mesh["cells"][i][:n]]
                    f = []
                    for j in range(n):
                        f.append((Nodes[j] + Nodes[(j + 1) % n]) / 2 - C)
                    f = np.array(f)

                    Norm = Mesh["normals"][Mesh["face_from_cell"][i][:n]]
                    Q = []
                    for j in range(n):
                        if Mesh["NeighbourCells"][i][j] != -10:
                            c = Mesh["CellCentre"][Mesh["NeighbourCells"][i][j]] - C
                            q = abs(np.sum(c * Norm[j])) / np.sum(c ** 2) ** (1 / 2)
                            Q.append(q)
                    for j in range(n):
                        q = abs(np.sum(f[j] * Norm[j])) / np.sum(f[j] ** 2) ** (1 / 2)
                        Q.append(q)
                    Vols.append(min(Q))
        return Vols

    def GenerateStatistics(self, StatType, MeshType):
        Mesh = self.window().Mesh
        if len(Mesh) > 0:
            if StatType == "Num":
                if MeshType == "All":
                    NN = len(Mesh["nodes"])
                    NF = len(Mesh["faces"])
                    NC = len(Mesh["cells"])
                elif MeshType == "Tri":
                    NN = 0
                    NF = 0
                    if Mesh["is_mixed_mesh"]:
                        NC = 0
                        for i in range(len(Mesh["nface_of_cell"])):
                            if Mesh["nface_of_cell"][i] == 3:
                                NC += 1
                    else:
                        NC = len(Mesh["cells"])
                elif MeshType == "Quad":
                    NN = 0
                    NF = 0
                    if Mesh["is_mixed_mesh"]:
                        NC = 0
                        for i in range(len(Mesh["nface_of_cell"])):
                            if Mesh["nface_of_cell"][i] == 4:
                                NC += 1
                    else:
                        NC = 0
                DX = 3.3
                DY = max([NN, NF, NC]) * 1.1
                stat = {"type": "Num", "id": "Num" + MeshType, "NN": NN, "NF": NF, "NC": NC, "DX": DX, "DY": DY,
                        "MinX": 0, "MinY": 0}
            elif StatType == "Vol" or StatType == "Len" or StatType == "AR" or StatType == "ER" or StatType == "VR" or StatType == "MA" or StatType == "SK" or StatType == "EQ" or StatType == "OQ":
                Vols = self.GenerateStatisticsRaw(StatType, MeshType)
                Vols = np.sort(np.array(Vols))
                dVols = Vols[-1] - Vols[0]
                LV = len(Vols)
                X = []
                Y = []
                N = self.N
                dVol = dVols / N
                j = 0
                I = 0
                for i in range(len(Vols)):
                    if j == N:
                        X.append(Vols[-1])
                        Y.append((LV - I) / LV)
                        j += 1
                        break
                    while Vols[i] >= Vols[0] + dVol * j:
                        X.append(Vols[0] + dVol * j)
                        j += 1
                        Y.append((i - I) / LV)
                        I = i
                if j <= N:
                    X.append(Vols[-1])
                    Y.append((LV - I) / LV)
                # print(X,max(Vols),Vols[-1])
                AVG = np.sum(Vols) / LV
                DX = dVols * 1.1
                DY = max(Y) + 0.1
                stat = {"type": StatType, "id": StatType + MeshType, "X": X, "Y": Y, "AVG": AVG, "DX": DX, "DY": DY,
                        "MinX": min(X) - 0.1 * dVols, "MinY": 0}
            self.displaymode = StatType
            self.displayMesh = MeshType
            self.shapes[StatType + MeshType] = stat
            self.DisplayModeChanged()

    def GenNum(self, NumObj):
        self.makeCurrent()
        NN = NumObj["NN"]
        NF = NumObj["NF"]
        NC = NumObj["NC"]
        Rect1 = [[[0, 0], [1, NN]], [1, 0, 0]]
        Rect2 = [[[1, 0], [2, NF]], [0, 1, 0]]
        Rect3 = [[[2, 0], [3, NC]], [0, 0, 1]]
        Rect = [Rect1, Rect2, Rect3]
        col = [0, 0, 0]
        font = "Helvetica"
        size = 18
        txt1 = [[0.1, NN], str(NN) + " nodes", col, font, size]
        txt2 = [[1.1, NF], str(NF) + " faces", col, font, size]
        txt3 = [[2.1, NC], str(NC) + " cells", col, font, size]
        text = [txt1, txt2, txt3]
        return Rect, text

    def GenVol(self, Obj):
        self.makeCurrent()
        X = Obj["X"]
        Y = Obj["Y"]
        AVG = Obj["AVG"]
        Rect = []
        for i in range(len(X) - 1):
            r = [[[X[i], 0], [X[i + 1], Y[i + 1]]], [1 if i % 2 == 0 else 0, 0, 1 if i % 2 == 1 else 0]]
            Rect.append(r)
        faces = [[X[0], 0], [X[0], 1], [X[0], 0], [AVG, 0], [AVG, 1], [AVG, 0], [X[-1], 0], [X[-1], 1], [X[-1], 0]]
        col = [0, 0, 0]
        font = "Helvetica"
        size = 18
        text = [[[X[0], max(Y) + 0.05], "Min " + str(round_to_n(X[0], 3)), col, font, size],
                [[AVG, max(Y) + 0.05], "Avg. " + str(round_to_n(AVG, 3)), col, font, size],
                [[X[-1], max(Y) + 0.05], "Max " + str(round_to_n(X[-1], 3)), col, font, size]]
        return Rect, faces, text

    def DisplayModeChanged(self):
        self.makeCurrent()
        self.render_queue = {"axisX": self.render_queue["axisX"], "axisY": self.render_queue["axisY"]}
        if self.displaymode + self.displaymodeMesh in self.shapes.keys():
            self.upadate_render_queue([self.displaymode + self.displaymodeMesh])
            DX = self.shapes[self.displaymode + self.displaymodeMesh]["DX"]
            DY = self.shapes[self.displaymode + self.displaymodeMesh]["DY"]
            aspect = self.aspect * self.YStrech
            self.YStrech = aspect / DX * DY
            self.aspect = aspect / self.YStrech
            self.zoom_scale = 1 / DX
            self.VP_zero = [self.shapes[self.displaymode + self.displaymodeMesh]["MinX"],
                            self.shapes[self.displaymode + self.displaymodeMesh]["MinY"]]
            self.update_projection_matrix()
        self.update()

    def upadate_render_queue(self, ids=None):
        self.makeCurrent()
        if ids is None:
            ids = self.shapes.keys()
        for id in ids:
            r_obj = self.shapes[id]
            if id in self.render_queue.keys():
                buffer_id = self.render_queue[id]["points_vbo"][0]
                if not (buffer_id is None):
                    # print("DelBuf",buffer_id)
                    glDeleteBuffers(1, [buffer_id])
                buffer_id = self.render_queue[id]["faces_vbo"][0]
                if not (buffer_id is None):
                    # print("DelBuf",buffer_id)
                    glDeleteBuffers(1, [buffer_id])
            color = [0.9, 0.9, 0.9]
            text = []
            points = []
            faces = []
            faces_vbo = [None, 0]
            point_vbo = [None, 0]
            Rect = []
            cm = [0, 0]
            if r_obj["type"] == "line":
                color = r_obj["color"]
                points, faces, cm = self.draw_line(r_obj)
            if r_obj["type"] == "rectangle":
                color = r_obj["color"]
                points, faces, cm = self.draw_rectangle(r_obj)
            elif r_obj["type"] == "param_line":
                color = r_obj["color"]
                points, faces, cm = self.draw_param_line(r_obj)
            elif r_obj["type"] == "point":
                color = r_obj["color"]
                points = [[r_obj["x"], r_obj["y"]]]
                faces = []
                cm = points[0]
            elif r_obj["type"] == "Num":
                Rect, text = self.GenNum(r_obj)
            elif r_obj["type"] == "Vol" or r_obj["type"] == "Len" or r_obj["type"] == "ER" or r_obj["type"] == "VR" or \
                    r_obj["type"] == "AR" or r_obj["type"] == "MA" or r_obj["type"] == "SK" or r_obj["type"] == "EQ" or \
                    r_obj["type"] == "OQ":
                color = [0, 0, 0]
                Rect, faces, text = self.GenVol(r_obj)
            elif r_obj["type"] == "axisX":
                col = [0, 0, 0]
                font = "Helvetica"
                size = 18
                aspect = self.aspect
                cm = (0, 0)
                color = [0.7, 0.7, 0.7]
                delta = 1 / self.zoom_scale
                d = 10 ** round(np.log(delta / 5) / np.log(10))
                d1 = d / 10
                dl = 10 ** round(np.log(1 / self.zoom_scale / aspect / 5) / np.log(10)) / 4 / 10
                points = []
                faces = []
                y = 0
                if self.VP_zero[1] > 0:
                    y = self.VP_zero[1]
                elif self.VP_zero[1] + 1 / aspect / self.zoom_scale < 0:
                    y = self.VP_zero[1] + 1 / aspect / self.zoom_scale
                for i in range(int(self.VP_zero[0] // d - 1), int((self.VP_zero[0] + 1 / self.zoom_scale) // d + 2)):
                    x = i * d
                    text.append([[x, y], str(round(x, 8)), col, font, size])
                    points.append([x, y])
                    faces.append([x, self.VP_zero[1] - 1])
                    faces.append([x, self.VP_zero[1] + 1 / aspect / self.zoom_scale + 1])
                    faces.append([x, self.VP_zero[1] - 1])
                faces.append([self.VP_zero[0] - 1, self.VP_zero[1] - 1])
                faces.append([self.VP_zero[0] - 1, y])
                for i in range(int(self.VP_zero[0] // d1 - 1), int((self.VP_zero[0] + 1 / self.zoom_scale) // d1 + 2)):
                    x = i * d1
                    faces.append([x, y])
                    faces.append([x, y + dl])
                    faces.append([x, y - dl])
                    faces.append([x, y])
                faces.append([self.VP_zero[0] + 1 / self.zoom_scale + 1, y])
            # self.VP_zero[0], self.VP_zero[0]+1/self.zoom_scale, self.VP_zero[1], self.VP_zero[1]+1/aspect/self.zoom_scale
            elif r_obj["type"] == "axisY":
                col = [0, 0, 0]
                font = "Helvetica"
                size = 18
                aspect = self.aspect
                cm = (0, 0)
                color = [0.7, 0.7, 0.7]
                delta = 1 / self.zoom_scale / aspect
                d = 10 ** round(np.log(delta / 5) / np.log(10))
                d1 = d / 10
                dl = 10 ** round(np.log(1 / self.zoom_scale / 5) / np.log(10)) / 4 / 10
                points = []
                faces = []
                x = 0
                if self.VP_zero[0] > 0:
                    x = self.VP_zero[0]
                elif self.VP_zero[0] + 1 / self.zoom_scale < 0:
                    x = self.VP_zero[0] + 1 / self.zoom_scale
                for i in range(int(self.VP_zero[1] // d - 1),
                               int((self.VP_zero[1] + 1 / aspect / self.zoom_scale) // d + 2)):
                    y = i * d
                    text.append([[x, y], str(round(y, 8)), col, font, size])
                    points.append([x, y])
                    faces.append([self.VP_zero[0] - 1, y])
                    faces.append([self.VP_zero[0] + 1 / self.zoom_scale + 1, y])
                    faces.append([self.VP_zero[0] - 1, y])
                faces.append([self.VP_zero[0] - 1, self.VP_zero[1] - 1])
                faces.append([x, self.VP_zero[1] - 1])
                for i in range(int(self.VP_zero[1] // d1 - 1),
                               int((self.VP_zero[1] + 1 / aspect / self.zoom_scale) // d1 + 2)):
                    y = i * d1
                    faces.append([x, y])
                    faces.append([x + dl, y])
                    faces.append([x - dl, y])
                    faces.append([x, y])
                faces.append([x, self.VP_zero[1] + 1 / aspect / self.zoom_scale + 1])

            self.render_queue[id] = {"color": color, "points": points, "faces": faces, "cm": cm, "text": text,
                                     "points_vbo": point_vbo, "faces_vbo": faces_vbo, "Rect": Rect}


class GLWidget(QGLWidget):
    def __init__(self, parent=None):
        super(GLWidget, self).__init__(parent)
        #glutInit()
        w = 800
        h = 600
        self.setMinimumSize(w, h)
        self.setMouseTracking(True)
        self.shapes = [{"name": "AxisX", "id": "axisX", "type": "axisX", "children": [], "parent": "root"},
                       {"name": "AxisY", "id": "axisY", "type": "axisY", "children": [],
                        "parent": "root"}]  # List to store shapes
        self.current_shape = {"name": "", "color": [0, 0, 0], "id": "", "type": "", "children": [], "parent": ""}
        self.render_queue = {}
        self.mode = 'line'
        self.zoom_scale = 1.0
        self.VP_zero = [0, 0]
        self.IDs = {"line": 0, "circle": 0, "arc": 0, "param_line": 0, "group": 0, "axis": 0, "point": 0,
                    "rectangle": 0, "selection": 0}
        self.aspect = w / h
        self.move_start = []
        self.binding = False
        self.mesh_edit = False
        self.mesh_edit_mode = "move_node"
        self.mesh_edit_obj = None
        self.tmp_shapes = []
        self.MeshTxt = False

        self.TextRenderer=None
        self.texts=[]
        self.text_colors=[]
        self.text_positions=[]
        self.text_sizes=[]
        self.text_rots=[]

    def add_text(self, pos, text, color, size, rot=None):
        if isinstance(text, list):
            self.texts.extend(text)
            self.text_colors.extend(color)
            self.text_positions.extend(pos)
            self.text_sizes.extend(size)
            if rot:
                self.text_rots.extend(rot)
            else:
                self.text_rots.extend([0]*len(text))
        else:
            self.texts.append(text)
            self.text_colors.append(color)
            self.text_positions.append(pos)
            self.text_sizes.append(size)
            if rot:
                self.text_rots.append(rot)
            else:
                self.text_rots.append(0)




    def mouseMoveEvent(self, event):
        self.makeCurrent()
        x, y = self.transformPosition(event.pos())
        N = round(np.log(self.zoom_scale) / np.log(10)) + 3
        if N < 0:
            N = 0
        x = round(x, N)
        y = round(y, N)
        self.window().statusBar.showMessage(
            f"Mouse Position: ({x}, {y}) Mode: {self.mode} Scale: x{round(self.zoom_scale, 3)}")
        if self.mesh_edit:
            if self.mesh_edit_mode == "move_node" and not (self.mesh_edit_obj is None):
                self.mesh_edit_obj[1] = [x, y]
                pnts = self.window().Mesh["nodes"][self.mesh_edit_obj[2]]
                faces = []
                for i in range(len(pnts)):
                    faces.append(pnts[i])
                    faces.append([x, y])
                tmp_sh = {"faces": faces, "points": [[x, y]]}
                self.tmp_shapes = [tmp_sh]
                self.update_projection_matrix()
                self.update()
        elif self.mode == "move" and self.move_start:
            pos = [event.pos().x(), event.pos().y()]
            size = self.size()
            delta = [pos[0] - self.move_start[0], pos[1] - self.move_start[1]]
            delta[0] = (delta[0] / size.width()) / self.zoom_scale
            delta[1] = (-delta[1] / size.height()) / self.aspect / self.zoom_scale
            self.VP_zero[0] -= delta[0]
            self.VP_zero[1] -= delta[1]
            self.move_start = pos
            self.update_projection_matrix()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.mesh_edit:
            MWM = self.window().Mesh
            if self.mesh_edit_mode == "move_node" and not (self.mesh_edit_obj is None):
                MWM["nodes"][self.mesh_edit_obj[0]] = self.mesh_edit_obj[1]
                Changed = {"cells": MWM["cell_from_node"][self.mesh_edit_obj[0]],
                           "faces": MWM["face_from_node"][self.mesh_edit_obj[0]]}
                MWM["normals"], MWM["normals_signs"], MWM["Faces_Areas"], MWM["Cells_Volumes"], MWM[
                    "CellCentre"] = UpdateMeshProp(Changed, MWM["nodes"], MWM["faces"], MWM["cells"],
                                                   MWM["face_from_cell"], MWM["cell_from_face"], MWM["normals"],
                                                   MWM["normals_signs"], MWM["Faces_Areas"], MWM["Cells_Volumes"],
                                                   MWM["CellCentre"])
                self.window().VFilled[self.mesh_edit_obj[3]] = self.mesh_edit_obj[1]
                self.mesh_edit_obj = None
                self.upadate_render_queue(ids=["Mesh", "PointsCloud"])
                self.tmp_shapes = []
                self.update_projection_matrix()
                self.update()
        elif self.mode == "move":
            self.move_start = []

    def wheelEvent(self, event):
        self.makeCurrent()
        if not self.move_start:
            num_degrees = event.angleDelta() / 8
            Xz, Yz = self.transformPosition(event.pos())
            num_steps = num_degrees.y() / 15
            dz = 1
            if num_steps > 0:
                dz = 1 / 1.1
            else:
                dz = 1.1
            self.VP_zero[0] = Xz + (self.VP_zero[0] - Xz) / dz
            self.VP_zero[1] = Yz + (self.VP_zero[1] - Yz) / dz
            self.zoom_scale = self.zoom_scale * dz
            # print(self.zoom_scale)
            self.update_projection_matrix()
            self.update()

    def initializeGL(self):
        self.makeCurrent()
        print(f"Initializing OpenGL for {self.__class__.__name__}")
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_POINT_SMOOTH)

        version = glGetString(GL_VERSION).decode('utf-8')
        print(f"OpenGL version: {version}")

        self.TextRenderer=TextRenderer(font_size=48,size_factor=1/48)
        #self.TextRenderer.flip_y(True)

    # def renderText(self, x, y, text, color, font='Helvetica', size=12):
    #     self.makeCurrent()
    #     glColor3f(color[0], color[1], color[2])
    #     glRasterPos2f(x, y)
    #     font_style = GLUT_BITMAP_9_BY_15
    #
    #     if font == 'Times Roman' and size == 10:
    #         font_style = GLUT_BITMAP_TIMES_ROMAN_10
    #     elif font == 'Times Roman' and size == 24:
    #         font_style = GLUT_BITMAP_TIMES_ROMAN_24
    #     elif font == 'Helvetica' and size == 12:
    #         font_style = GLUT_BITMAP_HELVETICA_12
    #     elif font == 'Helvetica' and size == 18:
    #         font_style = GLUT_BITMAP_HELVETICA_18
    #
    #     for ch in text:
    #         glutBitmapCharacter(font_style, ctypes.c_int(ord(ch)))
    @staticmethod
    def debug_callback(self, source, gltype, id, severity, length, message, user_param):
        self.makeCurrent()
        print("Debug message from OpenGL:")
        print(f"Source: {source}")
        print(f"Type: {gltype}")
        print(f"ID: {id}")
        print(f"Severity: {severity}")
        print(f"Message: {message.decode('utf-8')}")

    def update_projection_matrix(self):
        self.makeCurrent()
        w = self.width()
        h = self.height()
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = w / h
        self.aspect = aspect
        glOrtho(self.VP_zero[0], self.VP_zero[0] + 1 / self.zoom_scale, self.VP_zero[1],
                self.VP_zero[1] + 1 / aspect / self.zoom_scale, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        self.upadate_render_queue(ids=["axisX"])
        self.upadate_render_queue(ids=["axisY"])

        mat, sx,sy=self.get_projection_mat_text()
        self.TextRenderer.change_projection(mat)
        self.TextRenderer.change_pixelToWorld(sx,sy)


    def get_projection_mat_text(self):

        left=self.VP_zero[0]
        right = left + 1 / self.zoom_scale
        bottom = self.VP_zero[1]
        top = bottom + 1 / (self.aspect * self.zoom_scale)
        far=1
        near=-1

        tx = -(right + left) / (right - left)
        ty = -(top + bottom) / (top - bottom)
        tz = -(far + near) / (far - near)

        w = self.width()
        h = self.height()
        sx = (right - left) / w
        sy = -(top - bottom) / h
        mat=np.array([
            [2 / (right - left), 0, 0, 0],
            [0, 2 / (top - bottom), 0, 0],
            [0, 0, -2 / (far - near), 0],
            [tx, ty, tz, 1]
        ], dtype=np.float32)

        return mat, sx,sy
        
    def resizeGL(self, w, h):
        self.makeCurrent()
        self.update_projection_matrix()

    def get_vp_coords(self):
        left = self.VP_zero[0]
        right = left + 1 / self.zoom_scale
        bottom = self.VP_zero[1]
        top = bottom + 1 / (self.aspect * self.zoom_scale)
        return left, right, bottom, top

    def filter_text(self, pos, text, size, col, rot,x_min,x_max,y_min,y_max):
        mask = ((pos[:, 0] > x_min) & (pos[:, 0] < x_max)&
                (pos[:, 1] > y_min) & (pos[:, 1] < y_max))
        if np.sum(mask)>10000:
            return True, [], [], [], [], []
        idx = np.flatnonzero(mask)
        pos_new = pos[idx]
        size_new = size[idx]
        col_new = col[idx]
        rot_new = rot[idx]
        text_new=[text[i] for i in idx]
        return False, pos_new, size_new, col_new, rot_new, text_new

    def paintGL(self):
        self.makeCurrent()
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        for sh in self.tmp_shapes:
            points = sh["points"]
            faces = sh["faces"]
            glColor3f(0, 1, 0)
            glBegin(GL_LINE_STRIP)
            for x, y in faces:
                glVertex2f(x, y)
            glEnd()
            glPointSize(5)
            glColor3f(0, 1, 1)
            glBegin(GL_POINTS)
            for x, y in points:
                glVertex2f(x, y)
            glEnd()
        for k in self.render_queue.keys():
            visible = self.render_queue[k]["visible"]
            if visible:
                text = self.render_queue[k]["text"]
                color = self.render_queue[k]["color"]
                points = self.render_queue[k]["points"]
                faces = self.render_queue[k]["faces"]
                points_vbo, points_vbo_L = self.render_queue[k]["points_vbo"]
                faces_vbo, faces_vbo_L = self.render_queue[k]["faces_vbo"]
                tri_vbo, tri_vbo_L = self.render_queue[k]["tri_vbo"]
                glColor3f(color[0], color[1], color[2])
                glBegin(GL_LINE_STRIP)
                if k == "axisX" or k == "axisY":
                    for x, y in faces:
                        glVertex3f(x, y, -0.5)
                else:
                    for x, y in faces:
                        glVertex2f(x, y)
                glEnd()
                if not (tri_vbo is None):
                    # print(self.render_queue[k])
                    glEnableClientState(GL_VERTEX_ARRAY)
                    glBindBuffer(GL_ARRAY_BUFFER, tri_vbo)
                    glVertexPointer(2, GL_FLOAT, 0, None)
                    glDrawArrays(GL_TRIANGLES, 0, tri_vbo_L)
                    glDisableClientState(GL_VERTEX_ARRAY)
                    glBindBuffer(GL_ARRAY_BUFFER, 0)
                if not ("selection" in k):
                    if not (faces_vbo is None):
                        # print(self.render_queue[k])
                        glEnableClientState(GL_VERTEX_ARRAY)
                        glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
                        glVertexPointer(2, GL_FLOAT, 0, None)
                        glDrawArrays(GL_LINES, 0, faces_vbo_L)
                        glDisableClientState(GL_VERTEX_ARRAY)
                        glBindBuffer(GL_ARRAY_BUFFER, 0)
                else:
                    if self.render_queue[k]["Pvis"]:
                        glEnableClientState(GL_VERTEX_ARRAY)
                        glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
                        glVertexPointer(2, GL_FLOAT, 0, None)
                        glDrawArrays(GL_LINES, 0, faces_vbo_L)
                        glDisableClientState(GL_VERTEX_ARRAY)
                        glBindBuffer(GL_ARRAY_BUFFER, 0)
                glPointSize(5)  # Установка размера точек
                glBegin(GL_POINTS)
                for x, y in points:
                    glVertex2f(x, y)
                glEnd()
                if not (points_vbo is None):
                    # print(self.render_queue[k])
                    glEnableClientState(GL_VERTEX_ARRAY)
                    glBindBuffer(GL_ARRAY_BUFFER, points_vbo)
                    glVertexPointer(2, GL_FLOAT, 0, None)
                    glDrawArrays(GL_POINTS, 0, points_vbo_L)
                    glDisableClientState(GL_VERTEX_ARRAY)
                    glBindBuffer(GL_ARRAY_BUFFER, 0)
                if k != "Mesh" :
                    for i in range(len(text)):
                        pos = [text[i][0][0],text[i][0][1],0]
                        self.add_text(pos, text[i][1], text[i][2], text[i][4])
        self.TextRenderer.render(self.texts, self.text_colors, self.text_positions, self.text_sizes, self.text_rots)
        self.texts = []
        self.text_colors = []
        self.text_positions = []
        self.text_sizes = []
        self.text_rots = []
        if self.MeshTxt and "Mesh" in self.render_queue.keys():
            visible = self.render_queue["Mesh"]["visible"]
            if visible:
                #t = time.time()
                text = self.render_queue["Mesh"]["text"]
                left, right, bottom, top = self.get_vp_coords()
                dw = right - left
                dh = top - bottom
                x_min, x_max = left - 0.1 * dh, right + 0.1 * dw
                y_min, y_max = bottom - 0.1 * dh, top + 0.1 * dh
                too_much, pos_new, size_new, col_new, rot_new, text_new = self.filter_text(text[0], text[1], text[2], text[3],
                                                                                 text[4], x_min, x_max, y_min, y_max)
                #print("T1", t - time.time())
                #t=time.time()
                if not too_much:
                    self.TextRenderer.render(text_new, col_new, pos_new, size_new,rot_new)
                #print("T2",t-time.time(),len(text_new),sum([len(t) for t in text_new]))



        shape = self.current_shape
        glColor3f(0.0, 1.0, 0.0)
        if shape['type'] == 'line':
            points, faces, cm = self.draw_line(shape)
            glBegin(GL_LINE_STRIP)
            for x, y in faces:
                glVertex2f(x, y)
            glEnd()
            glPointSize(5)
            glBegin(GL_POINTS)
            for x, y in points:
                glVertex2f(x, y)
            glEnd()
        elif shape['type'] == 'rectangle':
            if len(shape["corner2"]) == 2:
                points, faces, cm = self.draw_rectangle(shape)
            else:
                points = [shape["corner1"]]
                faces = []
            glBegin(GL_LINE_STRIP)
            for x, y in faces:
                glVertex2f(x, y)
            glEnd()
            glPointSize(5)
            glBegin(GL_POINTS)
            for x, y in points:
                glVertex2f(x, y)
            glEnd()
        elif shape['type'] == 'circle':
            points, faces, cm = self.draw_circle(shape)
            glBegin(GL_LINE_STRIP)
            for x, y in faces:
                glVertex2f(x, y)
            glEnd()
            glPointSize(5)
            glBegin(GL_POINTS)
            glVertex2f(cm[0], cm[1])
            glEnd()
        elif shape['type'] == 'arc':
            if "phi1" in shape.keys():
                points, faces, cm = self.draw_arc(shape)
            else:
                points = shape["centre"][:3]
                faces = []
            glBegin(GL_LINE_STRIP)
            for x, y in faces:
                glVertex2f(x, y)
            glEnd()
            glPointSize(5)
            glBegin(GL_POINTS)
            for x, y in points:
                glVertex2f(x, y)
            glEnd()
        elif shape['type'] == 'point':
            glPointSize(5)
            glBegin(GL_POINTS)
            glVertex2f(shape['x'], shape['y'])
            glEnd()

    def TreeSelectedId(self):
        self.makeCurrent()
        index = self.window().treeView.selectionModel().selectedIndexes()
        if index:
            index = index[0]
            index = self.window().treeView.model().itemFromIndex(index)
            if index.text() == "id":
                sel_obj = index.child(0).text()
            else:
                num_children = index.rowCount()
                # print("num_children",num_children)
                sel_obj = None
                for i in range(num_children):
                    child = index.child(i)
                    if child.text() == "id":
                        sel_obj = child
                        break
                if sel_obj is None:
                    # print("NONE")
                    sel_obj = "root"
                else:
                    sel_obj = sel_obj.child(0).text()
        else:
            # print("len=0")
            sel_obj = "root"
        return sel_obj

    def mousePressEvent(self, event):
        self.makeCurrent()
        x, y = self.transformPosition(event.pos())
        if self.mesh_edit:
            if self.mesh_edit_mode == "move_node":
                ind, _ = find_closest(np.array([x, y]), self.window().Mesh["nodes"])
                ind1, _ = find_closest(np.array([x, y]), self.window().VFilled)
                p = self.window().Mesh["nodes"][ind]
                if self.screen_distance(p, [x, y]) <= 15:
                    faces = self.window().Mesh["face_from_node"][ind]
                    n_nodes = []
                    for face in faces:
                        for p in self.window().Mesh["faces"][face]:
                            if p != ind and not (p in n_nodes):
                                n_nodes.append(p)
                    self.mesh_edit_obj = [ind, self.window().Mesh["nodes"][ind], n_nodes, ind1]
                    # print(self.mesh_edit_obj,self.window().Mesh["nodes"][ind])
                else:
                    self.mesh_edit_obj = None
            elif self.mesh_edit_mode == "add_node":
                p = np.array([x, y])
                ind, _ = find_closest(p, self.window().Mesh["CellCentre"])
                prec = 0.000000000001
                ind1 = DT.PointLocFS(p, self.window().Mesh["nodes"], self.window().Mesh["cells"],
                                     self.window().Mesh["NeighbourCells"], ind, prec)
                ind = ind1 if ind1 != -1 else ind
                # print(self.window().Mesh["cell_from_face"])
                self.window().Mesh = insertPoint(ind, p, self.window().Mesh)
                self.window().VFilled = np.append(self.window().VFilled, np.array([p]), axis=0)
                self.upadate_render_queue(ids=["Mesh", "PointsCloud"])
                self.update_projection_matrix()
                self.update()
            elif self.mesh_edit_mode == "swap_face":
                p = np.array([x, y])
                tmp = self.window().Mesh["nodes"][self.window().Mesh["faces"]]  # (N,2)[(M,2)]=(M,(2,2))
                tmp = np.sum(tmp, axis=1) / 2  # (M,2)
                ind, _ = find_closest(p, tmp)
                e1, e2 = self.window().Mesh["cell_from_face"][ind]
                if e1 != e2:
                    self.window().Mesh = Swap(ind, self.window().Mesh)
                    self.upadate_render_queue(ids=["Mesh"])
                    self.update_projection_matrix()
                    self.update()
        elif self.mode == "move":
            self.move_start = [event.pos().x(), event.pos().y()]
        else:
            if self.current_shape["type"] == "":
                sel_obj = self.TreeSelectedId()
                self.current_shape["parent"] = sel_obj
            if self.mode == 'line':
                if self.current_shape["type"] != "line":
                    id = "line" + str(self.IDs['line'])
                    self.IDs['line'] += 1
                    self.current_shape["id"] = id
                    self.current_shape["name"] = id
                    self.current_shape["type"] = "line"
                    self.current_shape["points"] = []
                    self.current_shape["closed"] = 0
                    self.current_shape["rs"] = []
                self.current_shape["points"].append([x, y])
                self.current_shape["rs"].append(0)
            elif self.mode == 'rectangle':
                if self.current_shape["type"] != "rectangle":
                    id = "rectangle" + str(self.IDs['rectangle'])
                    self.IDs['rectangle'] += 1
                    self.current_shape["id"] = id
                    self.current_shape["name"] = id
                    self.current_shape["type"] = "rectangle"
                    self.current_shape["corner1"] = [x, y]
                    self.current_shape["corner2"] = []
                else:
                    self.current_shape["corner2"] = [x, y]
            elif self.mode == 'circle':
                if self.current_shape["type"] != "circle":
                    id = "circle" + str(self.IDs['circle'])
                    self.IDs['circle'] += 1
                    self.current_shape["id"] = id
                    self.current_shape["name"] = id
                    self.current_shape["type"] = 'circle'
                    self.current_shape['centre'] = [x, y]
                    self.current_shape['radius'] = 0
                elif self.current_shape["type"] == 'circle':
                    radius = np.sqrt(
                        (x - self.current_shape["centre"][0]) ** 2 + (y - self.current_shape["centre"][1]) ** 2)
                    self.current_shape['radius'] = radius
            elif self.mode == 'arc':
                if self.current_shape["type"] != "arc":
                    id = "arc" + str(self.IDs['arc'])
                    self.IDs['arc'] += 1
                    self.current_shape["id"] = id
                    self.current_shape["name"] = id
                    self.current_shape["type"] = 'arc'
                    self.current_shape['centre'] = [[x, y]]
                    self.current_shape['radius'] = 0
                elif self.current_shape["type"] == 'arc':
                    if len(self.current_shape['centre']) == 1:
                        self.current_shape['centre'].append([x, y])
                    elif len(self.current_shape['centre']) == 2 and not ("phi1" in self.current_shape.keys()):
                        self.current_shape['centre'].append([x, y])
                        x1, y1 = self.current_shape['centre'][0]
                        x2, y2 = self.current_shape['centre'][1]
                        x3, y3 = self.current_shape['centre'][2]
                        g = ((x1 ** 2 - x3 ** 2) * (y1 - y2) + (y1 ** 2 - y3 ** 2) * (y1 - y2) + (x2 ** 2 - x1 ** 2) * (
                                    y1 - y3) + (y2 ** 2 - y1 ** 2) * (y1 - y3)) / (
                                        (x3 - x1) * (y1 - y2) - (x2 - x1) * (y1 - y3))
                        f = ((y1 ** 2 - y3 ** 2) * (x1 - x2) + (x1 ** 2 - x3 ** 2) * (x1 - x2) + (y2 ** 2 - y1 ** 2) * (
                                    x1 - x3) + (x2 ** 2 - x1 ** 2) * (x1 - x3)) / (
                                        (y3 - y1) * (x1 - x2) - (y2 - y1) * (x1 - x3))
                        c = -x1 ** 2 - y1 ** 2 - g * x1 - f * y1
                        centre = [-g / 2, -f / 2]
                        radius = np.sqrt((g / 2) ** 2 + (f / 2) ** 2 - c)
                        t1 = np.arccos((y1 - centre[1]) / radius) if (x1 - centre[
                            0]) / radius >= 0 else 2 * np.pi - np.arccos((y1 - centre[1]) / radius)
                        t2 = np.arccos((y2 - centre[1]) / radius) if (x2 - centre[
                            0]) / radius >= 0 else 2 * np.pi - np.arccos((y2 - centre[1]) / radius)
                        t3 = np.arccos((y3 - centre[1]) / radius) if (x3 - centre[
                            0]) / radius >= 0 else 2 * np.pi - np.arccos((y3 - centre[1]) / radius)
                        t1, t2 = min(t1, t2), max(t1, t2)
                        if t1 < t3 < t2:
                            phi1 = t1
                            phi2 = t2
                        else:
                            phi1 = t2 - 2 * np.pi
                            phi2 = t1
                        self.current_shape['phi1'] = phi1
                        self.current_shape['phi2'] = phi2
                        self.current_shape['centre'] = centre
                        self.current_shape['radius'] = radius
            elif self.mode == 'point':
                if self.current_shape["type"] != "point":
                    id = "point" + str(self.IDs['point'])
                    self.IDs['point'] += 1
                    self.current_shape["id"] = id
                    self.current_shape["name"] = id
                    self.current_shape["type"] = 'point'
                self.current_shape['x'] = x
                self.current_shape['y'] = y
        self.update()

    def transformPosition(self, point):
        self.makeCurrent()
        size = self.size()
        x = point.x()
        y = point.y()
        h = size.height()
        w = size.width()
        asp = w / h
        glX = self.VP_zero[0] + (x / size.width()) / self.zoom_scale
        glY = self.VP_zero[1] + (1 - y / size.height()) / asp / self.zoom_scale
        if self.binding:
            m = [99999999999999999, []]
            for sh in self.shapes:
                if sh["type"] == "circle":
                    p = sh["centre"]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "centre"]]
                elif sh["type"] == "line":
                    p = sh["points"][0]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "points", 0]]
                    p = sh["points"][-1]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "points", -1]]
                elif sh["type"] == "arc":
                    p = sh["centre"]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "centre"]]
                    p = [np.sin(sh["phi1"]) * sh["radius"] + sh["centre"][0],
                         np.cos(sh["phi1"]) * sh["radius"] + sh["centre"][1]]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "phi1"]]
                    p = [np.sin(sh["phi2"]) * sh["radius"] + sh["centre"][0],
                         np.cos(sh["phi2"]) * sh["radius"] + sh["centre"][1]]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "phi2"]]
                elif sh["type"] == "param_line":
                    xfunc = eval(f"lambda t: {sh['xfunc']}")
                    yfunc = eval(f"lambda t: {sh['yfunc']}")
                    p = [xfunc(sh["t1"]), yfunc(sh["t1"])]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "t1"]]
                    p = [xfunc(sh["t2"]), yfunc(sh["t2"])]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "t2"]]
                elif sh["type"] == "point":
                    p = [sh["x"], sh["y"]]
                    d = self.screen_distance(p, [glX, glY])
                    if d <= m[0]:
                        m = [d, [p, sh["id"], "x", "y"]]
            if m[0] <= 5:
                glX, glY = m[1][0]
        return (glX, glY)

    def screen_distance(self, p1, p2):
        size = self.size()
        return self.zoom_scale * (
                    ((p1[0] - p2[0]) * size.width()) ** 2 + ((p1[1] - p2[1]) * self.aspect * size.height()) ** 2) ** (
                    1 / 2)

    def draw_circle(self, obj):
        self.makeCurrent()
        center, radius = obj["centre"], obj["radius"]
        segments = 100
        points = []
        for i in range(segments):
            angle = 2.0 * np.pi * i / segments
            x = np.cos(angle) * radius + center[0]
            y = np.sin(angle) * radius + center[1]
            points.append((x, y))
        faces = points[:]
        faces.append(points[0])
        return [], faces, center

    def draw_arc(self, obj):
        self.makeCurrent()
        center, radius = obj["centre"], obj["radius"]
        phi1, phi2 = obj["phi1"], obj["phi2"]
        segments = 100
        faces = []
        for i in range(segments):
            angle = phi1 + (phi2 - phi1) * i / (segments - 1)
            x = np.sin(angle) * radius + center[0]
            y = np.cos(angle) * radius + center[1]
            faces.append((x, y))
        points = [[np.sin(phi1) * radius + center[0], np.cos(phi1) * radius + center[1]],
                  [np.sin(phi2) * radius + center[0], np.cos(phi2) * radius + center[1]]]
        return points, faces, center

    def draw_line(self, obj):
        self.makeCurrent()
        pnts = obj["points"]
        rs = obj["rs"]
        points = []
        faces = []
        for i in range(len(pnts) - 2):
            l1 = [pnts[i], pnts[i + 1]]
            l2 = [pnts[i + 1], pnts[i + 2]]
            r = rs[i]
            l1new, l2new, arc = self.make_conjunction(l1, l2, r)
            points.append(pnts[i + 1])
            if len(arc) > 0:
                points.append(l1new[1])
                points.append(l2new[0])
                _, arc_p, _ = self.draw_arc({"centre": arc[0], "radius": arc[1], "phi1": arc[2], "phi2": arc[3]})
                faces.extend(arc_p)
            else:
                faces.append(pnts[i + 1])
        if obj["closed"] > 0:
            l1 = [pnts[len(pnts) - 2], pnts[len(pnts) - 1]]
            l2 = [pnts[len(pnts) - 1], pnts[0]]
            r = rs[len(pnts) - 2]
            l1new, l2new, arc = self.make_conjunction(l1, l2, r)
            points.append(pnts[len(pnts) - 1])
            if len(arc) > 0:
                points.append(l1new[1])
                points.append(l2new[0])
                _, arc_p, _ = self.draw_arc({"centre": arc[0], "radius": arc[1], "phi1": arc[2], "phi2": arc[3]})
                faces.extend(arc_p)
            else:
                faces.append(pnts[len(pnts) - 1])
            l1 = [pnts[len(pnts) - 1], pnts[0]]
            l2 = [pnts[0], pnts[1]]
            r = rs[len(pnts) - 1]
            l1new, l2new, arc = self.make_conjunction(l1, l2, r)
            points.append(pnts[0])
            if len(arc) > 0:
                points.append(l1new[1])
                points.append(l2new[0])
                _, arc_p, _ = self.draw_arc({"centre": arc[0], "radius": arc[1], "phi1": arc[2], "phi2": arc[3]})
                faces.extend(arc_p)
            else:
                faces.append(pnts[0])
            faces.append(faces[0])
        else:
            points.insert(0, pnts[0])
            faces.insert(0, pnts[0])
            points.append(pnts[-1])
            faces.append(pnts[-1])
        cm = [0, 0]
        for p in pnts:
            cm[0] += p[0]
            cm[1] += p[1]
        cm[0] = cm[0] / len(pnts)
        cm[1] = cm[1] / len(pnts)
        return points, faces, cm

    def make_conjunction(self, l1, l2, r):
        self.makeCurrent()
        l1 = np.array(l1)
        l2 = np.array(l2)
        dl1 = l1[1] - l1[0]
        dl2 = l2[1] - l2[0]
        dl1m = (dl1[0] ** 2 + dl1[1] ** 2) ** (1 / 2)
        dl2m = (dl2[0] ** 2 + dl2[1] ** 2) ** (1 / 2)

        v = dl1[0] * dl2[1] - dl1[1] * dl2[0]
        if v == 0 or r <= 0:
            return l1, l2, []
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
            return l1new, l2new, [c, r, t1, t2]

    def draw_param_line(self, obj):
        self.makeCurrent()
        segments = 300
        xfunc = eval(f"lambda t: np.float32({obj['xfunc']})")
        yfunc = eval(f"lambda t: np.float32({obj['yfunc']})")
        t1 = obj["t1"]
        t2 = obj["t2"]
        points = [[xfunc(t1), yfunc(t1)], [xfunc(t2), yfunc(t2)]]
        faces = []
        for i in range(segments):
            t = t1 + (t2 - t1) * i / (segments - 1)
            x, y = xfunc(t), yfunc(t)
            faces.append([x, y])
        cm = [0, 0]
        for p in faces:
            cm[0] += p[0]
            cm[1] += p[1]
        cm[0] = cm[0] / len(faces)
        cm[1] = cm[1] / len(faces)
        return points, faces, cm

    def draw_rectangle(self, obj):
        self.makeCurrent()
        p1 = obj["corner1"]
        p3 = obj["corner2"]
        p2 = [p1[0], p3[1]]
        p4 = [p3[0], p1[1]]
        points = [p1, p2, p3, p4]
        cm = [(p1[0] + p3[0]) / 2, (p1[1] + p3[1]) / 2]
        faces = [p1, p2, p3, p4, p1]
        return points, faces, cm

    def AddSelection(self, StatType, MeshType, Mmin=-1, Mmax=-1, Low=-1, Top=-1):
        self.makeCurrent()
        name = StatType + MeshType
        if Mmin != -1 or Mmax != -1:
            if Mmin == -1:
                t1 = ""
            else:
                t1 = str(round_to_n(Mmin, 3))
            if Mmax == -1:
                t2 = ""
            else:
                t2 = str(round_to_n(Mmax, 3))
            name = f"{t1}<{name}<{t2}"
        elif Top != -1:
            name = f"Highest {round_to_n(Top, 2)}% {name}"
        elif Low != -1:
            name = f"Lowest {round_to_n(Low, 2)}% {name}"
        id = "selection" + str(self.IDs["selection"])
        self.IDs["selection"] += 1
        # print(StatType)
        self.current_shape = {"type": "selection", "id": id, "name": name, "visible": True, "color": [1, 0, 1],
                              "args": [Mmin, Mmax, Low, Top], "StatType": StatType, "MeshType": MeshType,
                              "parent": "root", "children": []}
        self.window().save_shape()

    def CreateSelection(self, StatType, Mmin=-1, Mmax=-1, Low=-1, Top=-1, MeshType="Tri"):
        self.makeCurrent()
        # print(StatType)
        Metric = self.window().glStatWidget.GenerateStatisticsRaw(StatType, MeshType)
        Metric = np.array(copy.deepcopy(Metric))
        mode = -1
        if Mmin != -1 or Mmax != -1:
            mode = 0
            if Mmin == -1:
                Mmin = np.min(Metric)
            elif Mmax == -1:
                Mmax = np.max(Metric)
        elif Top != -1:
            mode = 1
        elif Low != -1:
            mode = 2
        idxs = []
        if mode == 0:
            for i in range(len(Metric)):
                if Mmin <= Metric[i] <= Mmax:
                    idxs.append(i)
        else:
            SMetric = np.sort(Metric)
            LM = len(SMetric) - 1
            if mode == 1:
                I = int((100 - Top) / 100 * LM)
                m = SMetric[I]
                for i in range(len(Metric)):
                    if m <= Metric[i]:
                        idxs.append(i)
            elif mode == 2:
                I = int(Low / 100 * LM)
                m = SMetric[I]
                for i in range(len(Metric)):
                    if Metric[i] <= m:
                        idxs.append(i)
        tri = []
        faces = []
        Mesh = self.window().Mesh
        if Mesh["is_mixed_mesh"]:
            if MeshType == "Tri":
                idxs = np.where(Mesh["nface_of_cell"] == 3)[0][idxs]
            elif MeshType == "Quad":
                idxs = np.where(Mesh["nface_of_cell"] == 4)[0][idxs]
        if Mesh["is_mixed_mesh"]:
            if MeshType == "Tri":
                for idx in idxs:
                    t = Mesh["nodes"][Mesh["cells"][idx][:3]]
                    c = Mesh["CellCentre"][idx].copy()
                    c1 = c.copy()
                    c1[1] += 0.1
                    faces.append([c, c1])
                    tri.extend(t)
            elif MeshType == "Quad":
                for idx in idxs:
                    t = Mesh["nodes"][Mesh["cells"][idx][:4]]
                    c = Mesh["CellCentre"][idx].copy()
                    c1 = c.copy()
                    c1[1] += 0.1
                    faces.append([c, c1])
                    t1 = t[:3]
                    tri.extend(t1)
                    t2 = [t[2], t[3], t[0]]
                    tri.extend(t2)
            elif MeshType == "All":
                for idx in idxs:
                    if Mesh["nface_of_cell"][idx] == 3:
                        t = Mesh["nodes"][Mesh["cells"][idx][:3]]
                        c = Mesh["CellCentre"][idx].copy()
                        c1 = c.copy()
                        c1[1] += 0.1
                        faces.append([c, c1])
                        tri.extend(t)
                    elif Mesh["nface_of_cell"][idx] == 4:
                        t = Mesh["nodes"][Mesh["cells"][idx][:4]]
                        c = Mesh["CellCentre"][idx].copy()
                        c1 = c.copy()
                        c1[1] += 0.1
                        faces.append([c, c1])
                        t1 = t[:3]
                        tri.extend(t1)
                        t2 = [t[2], t[3], t[0]]
                        tri.extend(t2)
        else:
            for idx in idxs:
                t = Mesh["nodes"][Mesh["cells"][idx]]
                c = Mesh["CellCentre"][idx].copy()
                c1 = c.copy()
                c1[1] += 0.1
                faces.append([c, c1])
                tri.extend(t)
        tri = np.array(tri, np.float32).flatten()
        self.makeCurrent()
        tri_vbo = glGenBuffers(1)
        # print(tri_vbo)
        glBindBuffer(GL_ARRAY_BUFFER, tri_vbo)
        glBufferData(GL_ARRAY_BUFFER, tri.nbytes, tri, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        tri_vbo = [tri_vbo, len(tri) // 2]
        # print(len(tri)//2)
        # print(tri)
        faces = np.array(faces, dtype=np.float32).ravel()
        # print(faces[:30])
        faces_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
        glBufferData(GL_ARRAY_BUFFER, faces.nbytes, faces, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        faces_vbo = [faces_vbo, len(faces) // 2]
        return tri_vbo, faces_vbo

    def point_pixel_offset(self, p, dir, offset):
        size = self.size()
        k = (offset / self.zoom_scale) / (
                    (dir[0] * size.width()) ** 2 + (dir[1] * self.aspect * size.height()) ** 2) ** (1 / 2)
        p1 = p + k * dir
        return p1

    def upadate_render_queue(self, ids=None):
        self.makeCurrent()
        # print(ids,self.render_queue)
        if ids is None:
            ids = []
            for i in range(len(self.shapes)):
                ids.append(self.shapes[i]["id"])
        for id in ids:
            r_obj = "root"
            for i in range(len(self.shapes)):
                if self.shapes[i]["id"] == id:
                    r_obj = self.shapes[i]
                    break
            if r_obj != "root":
                if id in self.render_queue.keys():
                    if "visible" in self.render_queue[id].keys():
                        visible = self.render_queue[id]["visible"]
                    else:
                        visible = True
                    buffer_id = self.render_queue[id]["points_vbo"][0]
                    if not (buffer_id is None):
                        # print("DelBuf",buffer_id)
                        glDeleteBuffers(1, [buffer_id])
                    buffer_id = self.render_queue[id]["faces_vbo"][0]
                    if not (buffer_id is None):
                        # print("DelBuf",buffer_id)
                        glDeleteBuffers(1, [buffer_id])
                    buffer_id = self.render_queue[id]["tri_vbo"][0]
                    if not (buffer_id is None):
                        # print("DelBuf",buffer_id)
                        glDeleteBuffers(1, [buffer_id])
                else:
                    visible = True
                color = [0.9, 0.9, 0.9]
                text = []
                points = []
                faces = []
                faces_vbo = [None, 0]
                point_vbo = [None, 0]
                tri_vbo = [None, 0]
                cm = []
                if r_obj["type"] == "line":
                    color = r_obj["color"]
                    points, faces, cm = self.draw_line(r_obj)
                if r_obj["type"] == "rectangle":
                    color = r_obj["color"]
                    points, faces, cm = self.draw_rectangle(r_obj)
                elif r_obj["type"] == "circle":
                    color = r_obj["color"]
                    points, faces, cm = self.draw_circle(r_obj)
                elif r_obj["type"] == "arc":
                    color = r_obj["color"]
                    points, faces, cm = self.draw_arc(r_obj)
                elif r_obj["type"] == "param_line":
                    color = r_obj["color"]
                    points, faces, cm = self.draw_param_line(r_obj)
                elif r_obj["type"] == "point":
                    color = r_obj["color"]
                    points = [[r_obj["x"], r_obj["y"]]]
                    faces = []
                    cm = points[0]
                elif r_obj["type"] == "selection":
                    color = r_obj["color"]
                    tri_vbo, faces_vbo = self.CreateSelection(r_obj["StatType"], r_obj["args"][0], r_obj["args"][1],
                                                              r_obj["args"][2], r_obj["args"][3], r_obj["MeshType"])
                elif r_obj["type"] == "axisX":
                    col = [0, 0, 0]
                    font = "Helvetica"
                    size = 18
                    aspect = self.aspect
                    cm = (0, 0)
                    color = [0.7, 0.7, 0.7]
                    delta = 1 / self.zoom_scale
                    d = 10 ** round(np.log(delta / 5) / np.log(10))
                    d1 = d / 10
                    points = []
                    faces = []
                    y = 0
                    if self.VP_zero[1] > 0:
                        y = self.VP_zero[1]
                    elif self.VP_zero[1] + 1 / aspect / self.zoom_scale < 0:
                        y = self.VP_zero[1] + 1 / aspect / self.zoom_scale
                    for i in range(int(self.VP_zero[0] // d - 1),
                                   int((self.VP_zero[0] + 1 / self.zoom_scale) // d + 2)):
                        x = i * d
                        text.append([[x, y], str(round(x, 8)), col, font, size])
                        points.append([x, y])
                        faces.append([x, self.VP_zero[1] - 1])
                        faces.append([x, self.VP_zero[1] + 1 / aspect / self.zoom_scale + 1])
                        faces.append([x, self.VP_zero[1] - 1])
                    faces.append([self.VP_zero[0] - 1, self.VP_zero[1] - 1])
                    faces.append([self.VP_zero[0] - 1, y])
                    for i in range(int(self.VP_zero[0] // d1 - 1),
                                   int((self.VP_zero[0] + 1 / self.zoom_scale) // d1 + 2)):
                        x = i * d1
                        dl = d1 / 4
                        faces.append([x, y])
                        faces.append([x, y + dl])
                        faces.append([x, y - dl])
                        faces.append([x, y])
                    faces.append([self.VP_zero[0] + 1 / self.zoom_scale + 1, y])
                # self.VP_zero[0], self.VP_zero[0]+1/self.zoom_scale, self.VP_zero[1], self.VP_zero[1]+1/aspect/self.zoom_scale
                elif r_obj["type"] == "axisY":
                    col = [0, 0, 0]
                    font = "Helvetica"
                    size = 18
                    aspect = self.aspect
                    cm = (0, 0)
                    color = [0.7, 0.7, 0.7]
                    delta = 1 / self.zoom_scale
                    d = 10 ** round(np.log(delta / 5) / np.log(10))
                    d1 = d / 10
                    points = []
                    faces = []
                    x = 0
                    if self.VP_zero[0] > 0:
                        x = self.VP_zero[0]
                    elif self.VP_zero[0] + 1 / self.zoom_scale < 0:
                        x = self.VP_zero[0] + 1 / self.zoom_scale
                    for i in range(int(self.VP_zero[1] // d - 1),
                                   int((self.VP_zero[1] + 1 / aspect / self.zoom_scale) // d + 2)):
                        y = i * d
                        text.append([[x, y], str(round(y, 8)), col, font, size])
                        points.append([x, y])
                        faces.append([self.VP_zero[0] - 1, y])
                        faces.append([self.VP_zero[0] + 1 / self.zoom_scale + 1, y])
                        faces.append([self.VP_zero[0] - 1, y])
                    faces.append([self.VP_zero[0] - 1, self.VP_zero[1] - 1])
                    faces.append([x, self.VP_zero[1] - 1])
                    for i in range(int(self.VP_zero[1] // d1 - 1),
                                   int((self.VP_zero[1] + 1 / aspect / self.zoom_scale) // d1 + 2)):
                        y = i * d1
                        dl = d1 / 4
                        faces.append([x, y])
                        faces.append([x + dl, y])
                        faces.append([x - dl, y])
                        faces.append([x, y])
                    faces.append([x, self.VP_zero[1] + 1 / aspect / self.zoom_scale + 1])
                elif r_obj["type"] == "Boundaries":
                    color = r_obj["color"]
                    points = self.window().V
                    sfaces = []
                    FG = self.window().BoundFacesGroups
                    for i in range(len(FG)):
                        for f in FG[i]:
                            sfaces.append([points[f[0]], points[f[1]]])
                    L = len(sfaces) * 2
                    sfaces = np.array(sfaces, dtype=np.float32).ravel()
                    # print(sfaces[:30])
                    faces_vbo = glGenBuffers(1)
                    glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
                    glBufferData(GL_ARRAY_BUFFER, sfaces.nbytes, sfaces, GL_STATIC_DRAW)
                    glBindBuffer(GL_ARRAY_BUFFER, 0)
                    faces_vbo = [faces_vbo, L]
                elif r_obj["type"] == "PointsCloud":
                    color = r_obj["color"]
                    points_ = np.array(self.window().VFilled, dtype=np.float32)
                    L = len(points_)
                    points_ = points_.ravel()
                    point_vbo = glGenBuffers(1)
                    glBindBuffer(GL_ARRAY_BUFFER, point_vbo)
                    glBufferData(GL_ARRAY_BUFFER, points_.nbytes, points_, GL_STATIC_DRAW)
                    glBindBuffer(GL_ARRAY_BUFFER, 0)
                    point_vbo = [point_vbo, L]
                elif r_obj["type"] == "Mesh":
                    color = r_obj["color"]
                    MWM = self.window().Mesh
                    F = MWM["faces"]
                    N = MWM["nodes"]
                    sfaces = N[F]
                    L = len(sfaces) * 2
                    sfaces = np.array(sfaces, dtype=np.float32).ravel()
                    faces_vbo = glGenBuffers(1)
                    glBindBuffer(GL_ARRAY_BUFFER, faces_vbo)
                    glBufferData(GL_ARRAY_BUFFER, sfaces.nbytes, sfaces, GL_STATIC_DRAW)
                    glBindBuffer(GL_ARRAY_BUFFER, 0)
                    faces_vbo = [faces_vbo, L]
                    if self.MeshTxt:
                        t=time.time()
                        texts_num=len(MWM["CellCentre"])+len(MWM["faces"])+len(MWM["nodes"])
                        col = [0, 0, 0]
                        size = 12
                        sizes=size*np.ones(texts_num,dtype=np.float32)
                        colours=np.ones((texts_num,3),dtype=np.float32)
                        colours[:,0]*=col[0]
                        colours[:, 1] *= col[1]
                        colours[:, 2] *= col[2]
                        rots=np.zeros(texts_num,dtype=np.float32)
                        Nc = len(MWM["CellCentre"])
                        Nf = len(MWM["faces"])
                        Nn = len(MWM["nodes"])
                        N = Nc + Nf + Nn

                        positions = np.empty((N, 3), dtype=np.float32)

                        positions[:Nc, 0:2] = MWM["CellCentre"][:, :2]
                        positions[:Nc, 2] = 0.0

                        face_centres = MWM["nodes"][MWM["faces"]].mean(axis=1)  # (Nf, 2)
                        positions[Nc:Nc + Nf, 0:2] = face_centres
                        positions[Nc:Nc + Nf, 2] = 0.0


                        positions[Nc + Nf:, 0:2] = MWM["nodes"][:, :2]
                        positions[Nc + Nf:, 2] = 0.0

                        if MWM["is_mixed_mesh"]:
                            cell_texts = [
                                f'c{i} {MWM["nface_of_cell"][i]} {MWM["cells"][i]}\n{MWM["NeighbourCells"][i]} {MWM["face_from_cell"][i]}\n{MWM["normals_signs"][i]}'
                                for i in range(Nc)
                            ]
                        else:
                            cell_texts = [
                                f'c{i} {MWM["cells"][i]}\n{MWM["NeighbourCells"][i]} {MWM["face_from_cell"][i]}\n{MWM["normals_signs"][i]}'
                                for i in range(Nc)
                            ]

                        face_texts = [f'f{i} {MWM["cell_from_face"][i]}' for i in range(Nf)]
                        node_texts = [f'n{i}' for i in range(Nn)]

                        texts = cell_texts + face_texts + node_texts
                        text=[positions,texts,sizes,colours,rots]
                        print("update rq mesh txt",time.time()-t)

                # print(id)
                self.render_queue[id] = {"color": color, "points": points, "faces": faces, "cm": cm, "text": text,
                                         "points_vbo": point_vbo, "faces_vbo": faces_vbo, "tri_vbo": tri_vbo,
                                         "visible": visible, "Pvis": False}

                # print(id,self.render_queue)
        # print("-------------------------------")
        # print("ids",ids)
        # print("rq",self.render_queue)
        # print("shapes",self.shapes)


class CustomTreeView(QTreeView):
    def __init__(self, parent=None):
        super(CustomTreeView, self).__init__(parent)
        self.dragInProgress = False
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QTreeView.DragDrop)
        self.setHeaderHidden(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(parent.treeMenu)

    def isDescendantOf(self, ancestor, descendant):
        if descendant is None:
            return False
        else:
            parent = descendant.parent()
            while parent:
                if parent == ancestor:
                    return True
                parent = parent.parent()
            return False

    def ChildrenIndexFromIndex(self, index):
        if index.isValid():
            obj = self.model().itemFromIndex(index)
            if obj.text() == "Children":
                return index
            else:
                num_children = obj.rowCount()
                chil_obj = None
                for i in range(num_children):
                    child = obj.child(i)
                    if child.text() == "Children":
                        chil_obj = child
                        break
                if chil_obj is None:
                    # print("has no chil")
                    return chil_obj
                else:
                    # print("has chil",chil_obj.text())
                    return chil_obj.index()
        else:
            return index

    def hasChilItem(self, item):
        num_children = item.rowCount()
        for i in range(num_children):
            child = item.child(i)
            if child.text() == "Children":
                return True
        return False

    def dragEnterEvent(self, event):
        self.dragInProgress = True
        index = self.currentIndex()
        dragged_item = self.model().itemFromIndex(index)
        # print(self.hasChilItem(dragged_item))
        if self.hasChilItem(dragged_item):
            id = dragged_item.child(0).child(0).text()
            if id != "axisX" and id != "axisY":
                event.accept()
            else:
                event.ignore()
                self.dragInProgress = False
        else:
            event.ignore()
            self.dragInProgress = False

    def dragMoveEvent(self, event):
        index = self.indexAt(event.pos())
        chil_ind = self.ChildrenIndexFromIndex(index)
        if chil_ind is None:
            event.ignore()
        else:
            chil_obj = self.model().itemFromIndex(chil_ind)
            dragged_item = self.model().itemFromIndex(self.currentIndex())
            if self.isDescendantOf(dragged_item, chil_obj):
                event.ignore()
            else:
                event.accept()

    def rec_copy_shape(self, originl_id, copy_loc):
        GLW = self.window().glWidget
        for i in range(len(GLW.shapes)):
            if GLW.shapes[i]["id"] == originl_id:
                Copy_shape = copy.deepcopy(GLW.shapes[i])
                break
        clone_id = Copy_shape["type"] + str(GLW.IDs[Copy_shape["type"]])
        GLW.IDs[Copy_shape["type"]] += 1
        Copy_shape["name"] = Copy_shape["name"] + " copy"
        Copy_shape["id"] = clone_id
        Copy_shape["parent"] = copy_loc
        Children = Copy_shape["children"].copy()
        Copy_shape["children"] = []
        GLW.current_shape = copy.deepcopy(Copy_shape)
        self.window().save_shape()
        for i in range(len(Children)):
            ch = Children[i]
            ch_new_id = self.rec_copy_shape(ch, clone_id)
        # print(originl_id,copy_loc)
        return clone_id

    def dropEvent(self, event):
        index = self.indexAt(event.pos())
        chil_ind = self.ChildrenIndexFromIndex(index)
        chil_item = self.model().itemFromIndex(chil_ind)
        if chil_item is None:
            chil_item = self.model().invisibleRootItem()
            new_loc_id = "root"
        else:
            new_loc_id = chil_item.parent().child(0).child(0).text()
        dragged_item = self.model().itemFromIndex(self.currentIndex())
        dragged_id = dragged_item.child(0).child(0).text()
        if dragged_item:
            if not self.isDescendantOf(dragged_item, chil_item):
                GLW = self.window().glWidget
                Copy = event.keyboardModifiers() & Qt.ControlModifier
                dragged_row = dragged_item.row()
                dragged_parent = dragged_item.parent()
                clone_item = self.cloneItem(dragged_item)

                if Copy:
                    clone_id = self.rec_copy_shape(dragged_id, new_loc_id)

                else:
                    clone_id = dragged_id
                    chil_item.appendRow(clone_item)
                    for i in range(len(GLW.shapes)):
                        if GLW.shapes[i]["id"] == clone_id:
                            GLW.shapes[i]["parent"] = new_loc_id
                            break
                    if new_loc_id != "root":
                        for i in range(len(GLW.shapes)):
                            if GLW.shapes[i]["id"] == new_loc_id:
                                GLW.shapes[i]["children"].append(clone_id)
                                break
                    if dragged_parent:
                        dragged_parent.removeRow(dragged_row)
                        for i in range(len(GLW.shapes)):
                            try:
                                GLW.shapes[i]["children"].pop(GLW.shapes[i]["children"].index(dragged_id))
                                break
                            except:
                                pass
                    else:
                        self.model().removeRow(dragged_row)
                event.accept()
            else:
                event.ignore()
        else:
            event.ignore()
        # print(GLW.shapes)
        self.dragInProgress = False

    def cloneItem(self, item):
        clone = item.clone()
        for row in range(item.rowCount()):
            row_clones = []
            for column in range(item.columnCount()):
                child = item.child(row, column)
                if child:  # Проверяем, существует ли дочерний элемент
                    child_clone = self.cloneItem(child)
                    row_clones.append(child_clone)
                else:
                    row_clones.append(None)
            if row_clones:
                clone.appendRow(row_clones)
        return clone


class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.initUI()
        self.V = []
        self.BoundFacesGroups = []
        self.VFilled = []
        self.Mesh = {}
        self.MeshImported = ""
        self.B_Names = []
        self.hasBL = False
        self.BLMesh = {}
        self.BLBoundFacesGroups = []
        self.TriangBoundFacesGroups = []
        self.BLids = []
        self.VRaw = []
        self.BoundFacesGroupsRaw = []
        self.RoGrid = []
        self.boundPoints = []

    def add_group(self):
        sel_obj = self.glWidget.TreeSelectedId()
        if sel_obj == "root":
            item = self.root_node
        else:
            item = self.find_item_by_id(sel_obj)
            item = self.find_item_by_name("Children", item)
        id = self.glWidget.IDs["group"]
        self.glWidget.IDs["group"] += 1
        id = "group" + str(id)
        gr_obj = {"name": id, "id": id, "type": "group", "children": [], "parent": sel_obj}
        if sel_obj != "root":
            for i in range(len(self.glWidget.shapes)):
                if self.glWidget.shapes[i]["id"] == sel_obj:
                    self.glWidget.shapes[i]["children"].append(id)
                    break
        self.AddObj(item, gr_obj)
        self.glWidget.shapes.append(gr_obj)

    def hide_all(self):
        for id in self.glWidget.render_queue.keys():
            if id != "axisX" and id != "axisY":
                self.glWidget.render_queue[id]["visible"] = False
        self.glWidget.update()

    def show_all(self):
        for id in self.glWidget.render_queue.keys():
            if id != "axisX" and id != "axisY":
                self.glWidget.render_queue[id]["visible"] = True
        self.glWidget.update()

    def SpawnSaveDialog(self):
        dialog = SaveDialog(self)
        dialog.exec_()

    def SpawnImportDialog(self):
        dialog = ImportDialog(self)
        dialog.exec_()

    def move_mode(self):
        self.glWidget.mode = "move"

    def activate_binding(self):
        self.glWidget.binding = not (self.glWidget.binding)
        if self.glWidget.binding:
            self.binding_button.setText("Deactivate binding")
        else:
            self.binding_button.setText("Activate binding")

    def initUI(self):
        self.statusBar = self.statusBar()
        self.draw_button_actions = [["Line", self.draw_line], ["Circle", self.draw_circle], ["Arc", self.draw_arc],
                                    ["Param. line", self.draw_param_line], ["Point", self.draw_point],
                                    ["Rectangle", self.draw_rectangle]]
        self.toolbar = QToolBar("Toolbar")
        self.addToolBar(Qt.TopToolBarArea, self.toolbar)

        self.add_group_button = QPushButton("Add Group", self)
        self.add_group_button.clicked.connect(self.add_group)
        self.toolbar.addWidget(self.add_group_button)

        self.show_all_button = QPushButton("Show all", self)
        self.show_all_button.clicked.connect(self.show_all)
        self.toolbar.addWidget(self.show_all_button)

        self.hide_all_button = QPushButton("Hide all", self)
        self.hide_all_button.clicked.connect(self.hide_all)
        self.toolbar.addWidget(self.hide_all_button)
        # Button to switch modes
        self.draw_button = QPushButton("Line", self)
        handler_draw = self.button_press_event_generator(self.draw_button_actions)
        self.draw_button.mousePressEvent = handler_draw
        self.toolbar.addWidget(self.draw_button)

        self.move_button = QPushButton("Move", self)
        self.move_button.clicked.connect(self.move_mode)
        self.toolbar.addWidget(self.move_button)

        self.binding_button = QPushButton("Activate binding", self)
        self.binding_button.clicked.connect(self.activate_binding)
        self.toolbar.addWidget(self.binding_button)

        # Button to save Shape
        self.save_shape_button = QPushButton("Save Cur. Shape", self)
        self.save_shape_button.clicked.connect(self.save_shape)
        self.toolbar.addWidget(self.save_shape_button)

        self.save_project_button = QPushButton("Save Project/Mesh", self)
        self.save_project_button.clicked.connect(self.SpawnSaveDialog)
        self.toolbar.addWidget(self.save_project_button)

        self.import_button = QPushButton("Import", self)
        self.import_button.clicked.connect(self.SpawnImportDialog)
        self.toolbar.addWidget(self.import_button)

        self.toolbar1 = QToolBar("Toolbar")
        self.addToolBar(Qt.TopToolBarArea, self.toolbar1)

        self.ExitMeshEdit_button = QPushButton("Exit Mesh Edit", self)
        self.ExitMeshEdit_button.clicked.connect(self.ExitMeshEdit)
        self.toolbar1.addWidget(self.ExitMeshEdit_button)

        self.MoveNode_button = QPushButton("Move Node", self)
        self.MoveNode_button.clicked.connect(self.MoveNode)
        self.toolbar1.addWidget(self.MoveNode_button)

        self.AddNode_button = QPushButton("Add Node", self)
        self.AddNode_button.clicked.connect(self.AddNode)
        self.toolbar1.addWidget(self.AddNode_button)

        self.SwapFace_button = QPushButton("Swap Face", self)
        self.SwapFace_button.clicked.connect(self.SwapFace)
        self.toolbar1.addWidget(self.SwapFace_button)

        self.toolbar1.hide()

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QHBoxLayout()
        self.central_widget.setLayout(layout)

        self.treeModel = QStandardItemModel()
        self.treeView = CustomTreeView(self)
        self.treeView.setModel(self.treeModel)

        layout.addWidget(self.treeView, 1)
        self.setupModelData()

        self.glWidget = GLWidget(self)
        self.glStatWidget = StatGLWidget(self)
        statLayout = QVBoxLayout()
        statButtonsLayout = QHBoxLayout()
        self.generate_data_button = QPushButton("Generate data", self)
        self.generate_data_button.clicked.connect(self.generate_data)
        self.data_type_box = QComboBox(self)
        self.data_type_box.addItem("Elements numbers")
        self.data_type_box.addItem("Volumes")
        self.data_type_box.addItem("Lenghts")
        self.data_type_box.addItem("Aspect ratio")
        self.data_type_box.addItem("Volume ratio")
        self.data_type_box.addItem("Edge ratio")
        self.data_type_box.addItem("Max angle")
        self.data_type_box.addItem("Skewness")
        self.data_type_box.addItem("Element quality")
        self.data_type_box.addItem("Orthogonal quality")
        self.data_type_box.currentIndexChanged.connect(self.data_type_changed)
        self.mesh_type_box = QComboBox(self)
        self.mesh_type_box.addItem("All")
        self.mesh_type_box.addItem("Tri")
        self.mesh_type_box.addItem("Quad")
        self.mesh_type_box.currentIndexChanged.connect(self.mesh_type_changed)
        self.line_N = QLineEdit("10")
        statButtonsLayout.addWidget(self.data_type_box)
        statButtonsLayout.addWidget(self.mesh_type_box)
        statButtonsLayout.addWidget(self.generate_data_button)
        statButtonsLayout.addWidget(QLabel("N"))
        statButtonsLayout.addWidget(self.line_N)
        statLayout.addLayout(statButtonsLayout, 1)
        statLayout.addWidget(self.glStatWidget, 10)
        GLlayout = QVBoxLayout()
        GLlayout.addWidget(self.glWidget, 4)
        GLlayout.addLayout(statLayout, 1)
        layout.addLayout(GLlayout, 4)

        self.createRightPanel()
        layout.addWidget(self.rightPanel, 1)
        self.statusBar.setStyleSheet("background-color: #f0f0f0;")
        self.central_widget.setStyleSheet("background-color: #f0f0f0;")
        self.setWindowTitle("2D Mesh Editor")

    def ExitMeshEdit(self):
        self.glWidget.mesh_edit = False
        self.glWidget.mesh_edit_mode = "move_node"
        self.glWidget.mesh_edit_obj = None
        self.glWidget.tmp_shapes = []
        self.toolbar1.hide()
        self.toolbar.show()

    def MoveNode(self):
        self.glWidget.mesh_edit_mode = "move_node"

    def AddNode(self):
        self.glWidget.mesh_edit_mode = "add_node"

    def SwapFace(self):
        self.glWidget.mesh_edit_mode = "swap_face"

    def data_type_changed(self, index):
        if self.data_type_box.itemText(index) == "Elements numbers":
            self.glStatWidget.displaymode = "Num"
        elif self.data_type_box.itemText(index) == "Volumes":
            self.glStatWidget.displaymode = "Vol"
        elif self.data_type_box.itemText(index) == "Lenghts":
            self.glStatWidget.displaymode = "Len"
        elif self.data_type_box.itemText(index) == "Aspect ratio":
            self.glStatWidget.displaymode = "AR"
        elif self.data_type_box.itemText(index) == "Volume ratio":
            self.glStatWidget.displaymode = "VR"
        elif self.data_type_box.itemText(index) == "Edge ratio":
            self.glStatWidget.displaymode = "ER"
        elif self.data_type_box.itemText(index) == "Max angle":
            self.glStatWidget.displaymode = "MA"
        elif self.data_type_box.itemText(index) == "Skewness":
            self.glStatWidget.displaymode = "SK"
        elif self.data_type_box.itemText(index) == "Element quality":
            self.glStatWidget.displaymode = "EQ"
        elif self.data_type_box.itemText(index) == "Orthogonal quality":
            self.glStatWidget.displaymode = "OQ"
        self.glStatWidget.DisplayModeChanged()
        # print(f"Выбран элемент: {self.data_type_box.itemText(index)}")

    def mesh_type_changed(self, index):
        if self.mesh_type_box.itemText(index) == "Tri":
            self.glStatWidget.displaymodeMesh = "Tri"
        elif self.mesh_type_box.itemText(index) == "Quad":
            if self.Mesh["is_mixed_mesh"]:
                self.glStatWidget.displaymodeMesh = "Quad"
        elif self.mesh_type_box.itemText(index) == "All":
            self.glStatWidget.displaymodeMesh = "All"
        self.glStatWidget.DisplayModeChanged()

    def generate_data(self):
        try:
            N = int(self.line_N.text())
            if N > 2:
                self.glStatWidget.N = N
        except:
            pass
        self.glStatWidget.GenerateStatistics(self.glStatWidget.displaymode, self.glStatWidget.displaymodeMesh)

    def createRightPanel(self):
        self.rightPanel = QGroupBox("Mesh control")
        panelLayout = QVBoxLayout()

        self.tableWidget = CustomTableWidget(parent=self, row=3, col=5)
        self.tableWidget.setHorizontalHeaderLabels(["B. name", "id", "P. num.", "CurvMinSize", "CurvMinAngle"])
        header = self.tableWidget.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)

        panelLayout.addWidget(self.tableWidget)

        self.addButton = QPushButton("Add row")
        self.addButton.clicked.connect(lambda: self.addRow(self.tableWidget))
        panelLayout.addWidget(self.addButton)

        hbox_points = QHBoxLayout()
        hbox_points.addWidget(QLabel("Cavity points"))
        self.line_CavityPoints = QLineEdit("")
        hbox_points.addWidget(self.line_CavityPoints)
        self.generateBoundButton = QPushButton("Generate")
        self.generateBoundButton.clicked.connect(self.generateBounds)
        hbox_points.addWidget(self.generateBoundButton)
        panelLayout.addLayout(hbox_points)

        self.BLtableWidget = CustomTableWidget(parent=self, row=0, col=7)  # Пример с 5 строками и 3 столбцами
        self.BLtableWidget.setHorizontalHeaderLabels(["B. name", "N", "k", "h0", "CS", "SM", "Dir."])
        header = self.BLtableWidget.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)

        panelLayout.addWidget(self.BLtableWidget)

        self.BLaddButton = QPushButton("Add row")
        self.BLaddButton.clicked.connect(lambda: self.addRow(self.BLtableWidget))
        panelLayout.addWidget(self.BLaddButton)

        hbox_genBL = QHBoxLayout()
        self.generateBLButton = QPushButton("Generate")
        self.generateBLButton.clicked.connect(self.generateBL)
        hbox_genBL.addWidget(self.generateBLButton)
        panelLayout.addLayout(hbox_genBL)

        self.PointsGenerator = QGroupBox("Points Generator")
        PointsGeneratorLayout = QVBoxLayout()
        hbox_AdPnts = QHBoxLayout()
        hbox_AdPnts.addWidget(QLabel("Additional points"))
        self.line_AdPnts = QLineEdit("")
        hbox_AdPnts.addWidget(self.line_AdPnts)
        PointsGeneratorLayout.addLayout(hbox_AdPnts)
        vbox_PointsGeneratorParams = QVBoxLayout()

        hbox_Nxy = QHBoxLayout()
        hbox_Nxy.addWidget(QLabel("Nx"))
        self.line_Nx = QLineEdit("20")
        hbox_Nxy.addWidget(self.line_Nx)
        # vbox_PointsGeneratorParams.addLayout(hbox_Nx)

        # hbox_Ny = QHBoxLayout()
        hbox_Nxy.addWidget(QLabel("Ny"))
        self.line_Ny = QLineEdit("20")
        hbox_Nxy.addWidget(self.line_Ny)
        vbox_PointsGeneratorParams.addLayout(hbox_Nxy)

        hbox_parKAtt = QHBoxLayout()
        hbox_parKAtt.addWidget(QLabel("K"))
        self.line_parK = QLineEdit("1.05")
        hbox_parKAtt.addWidget(self.line_parK)
        # vbox_PointsGeneratorParams.addLayout(hbox_parKAtt)

        # hbox_parKAtt = QHBoxLayout()
        hbox_parKAtt.addWidget(QLabel("Attempts"))
        self.line_parAttempts = QLineEdit("30")
        hbox_parKAtt.addWidget(self.line_parAttempts)
        vbox_PointsGeneratorParams.addLayout(hbox_parKAtt)

        hbox_parMinMax_dens = QHBoxLayout()
        hbox_parMinMax_dens.addWidget(QLabel("Min dens."))
        self.line_parBackground_dens = QLineEdit("20")
        hbox_parMinMax_dens.addWidget(self.line_parBackground_dens)
        # vbox_PointsGeneratorParams.addLayout(hbox_parBackground_dens)

        # hbox_parMinMax_dens = QHBoxLayout()
        hbox_parMinMax_dens.addWidget(QLabel("Max dens."))
        self.line_parMax_dens = QLineEdit("300")
        hbox_parMinMax_dens.addWidget(self.line_parMax_dens)
        vbox_PointsGeneratorParams.addLayout(hbox_parMinMax_dens)

        hbox_parMinMax_sample = QHBoxLayout()
        hbox_parMinMax_sample.addWidget(QLabel("Min sample"))
        self.line_parMin_sample = QLineEdit("1")
        hbox_parMinMax_sample.addWidget(self.line_parMin_sample)
        # vbox_PointsGeneratorParams.addLayout(hbox_parMinMax_sample)

        # hbox_parMinMax_sample = QHBoxLayout()
        hbox_parMinMax_sample.addWidget(QLabel("Max sample"))
        self.line_parMax_sample = QLineEdit("2")
        hbox_parMinMax_sample.addWidget(self.line_parMax_sample)
        vbox_PointsGeneratorParams.addLayout(hbox_parMinMax_sample)

        self.DensTableWidget = CustomTableWidget(parent=self, row=3, col=2)  # Пример с 5 строками и 3 столбцами
        self.DensTableWidget.setHorizontalHeaderLabels(["id", "Density"])
        header = self.DensTableWidget.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        vbox_PointsGeneratorParams.addWidget(self.DensTableWidget)
        self.addDensButton = QPushButton("Add row")
        self.addDensButton.clicked.connect(lambda: self.addRow(self.DensTableWidget))
        vbox_PointsGeneratorParams.addWidget(self.addDensButton)

        self.generateButton = QPushButton("Generate")
        self.generateButton.clicked.connect(self.generatePoints0)
        self.generateButton1 = QPushButton("Generate 1")
        self.generateButton1.clicked.connect(self.generatePoints1)
        hbox_Generate = QHBoxLayout()
        hbox_Generate.addWidget(self.generateButton)
        hbox_Generate.addWidget(self.generateButton1)
        vbox_PointsGeneratorParams.addLayout(hbox_Generate)
        PointsGeneratorLayout.addLayout(vbox_PointsGeneratorParams)

        self.PointsGenerator.setLayout(PointsGeneratorLayout)
        panelLayout.addWidget(self.PointsGenerator)

        self.triangulateButton = QPushButton("Triangulate")
        self.triangulateButton.clicked.connect(self.Triangulate)
        panelLayout.addWidget(self.triangulateButton)

        self.rightPanel.setLayout(panelLayout)

    def generateBL(self):
        Faces, Cells = [], []
        cell_from_face, face_from_cell, NeighbourCells = [], [], []
        NewBoundFacesGroups = []
        AllSides = []
        ids = []
        V = copy.deepcopy(self.VRaw)
        BFG = copy.deepcopy(self.BoundFacesGroupsRaw)
        AllBnames = self.B_Names
        BLTable = self.read_table_data(self.BLtableWidget)
        for i in range(len(BLTable)):
            try:
                BLTable[i][0] = AllBnames.index(BLTable[i][0])
            except:
                BLTable[i][0] = -1

        try:
            # minX,maxX=np.min(np.array(V)[::,0]),np.max(np.array(V)[::,0])
            # minY,maxY=np.min(np.array(V)[::,1]),np.max(np.array(V)[::,1])
            RefAreas = self.genRefAreas()
            # Nx=int(self.line_Nx.text())
            Ny = int(self.line_Ny.text())
            K = float(self.line_parK.text())
            Background_dens = float(self.line_parBackground_dens.text())
            Max_dens = float(self.line_parMax_dens.text())
            V, BFG = DT.SubDivBoundsW(V, V, BFG, K, Background_dens, Max_dens, RefAreas)
        except Exception as err:
            print(f"Unable to make subdivision: {err}")

        for i in range(len(BLTable)):
            row = BLTable[i]
            id = row[0]
            if id != -1:
                ids.append(id)
                N = int(row[1])
                k = float(row[2])
                h0 = float(row[3])
                CS = float(row[4])
                SM = float(row[5])
                point = [100, 121.123]
                sgn = float(row[6])
                sgn = 1 if sgn > 0 else -1
                BoundFacesGroup = BFG[id]
                V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroup, Sides = DT.BoundLayers(
                    V.copy(), Faces.copy(), Cells.copy(), cell_from_face, face_from_cell, NeighbourCells,
                    BoundFacesGroup.copy(), k, h0, N, point, sgn, CS, SM)
                NewBoundFacesGroups.append(NewBoundFacesGroup)
                AllSides.extend(Sides)

        V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroups, RawBoundFacesGroups = DT.AutoMergeBL(
            V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroups, AllSides, 1)

        Faces, cell_from_face, NewBoundFacesGroups = DT.AddOtherBfaces(Faces, cell_from_face, NewBoundFacesGroups, BFG,
                                                                       ids)

        AllRawBoundFacesGroups = []
        for i in range(len(BFG)):
            if i in ids:
                AllRawBoundFacesGroups.append(RawBoundFacesGroups[ids.index(i)])
            else:
                AllRawBoundFacesGroups.append(BFG[i])

        boundPoints = []
        for i in range(len(AllRawBoundFacesGroups)):
            for j in range(len(AllRawBoundFacesGroups[i])):
                p1, p2 = AllRawBoundFacesGroups[i][j]
                if not (p1 in boundPoints):
                    boundPoints.append(p1)
                if not (p2 in boundPoints):
                    boundPoints.append(p2)
        for i in range(len(boundPoints)):
            boundPoints[i] = V[boundPoints[i]]

        Faces, Cells = [], []
        cell_from_face, face_from_cell, NeighbourCells = [], [], []
        NewBoundFacesGroups = []
        AllSides = []
        ids = []
        V = copy.deepcopy(self.VRaw)
        BFG = copy.deepcopy(self.BoundFacesGroupsRaw)
        AllBnames = self.B_Names
        BLTable = self.read_table_data(self.BLtableWidget)
        for i in range(len(BLTable)):
            try:
                BLTable[i][0] = AllBnames.index(BLTable[i][0])
            except:
                BLTable[i][0] = -1

        try:
            minX, maxX = np.min(np.array(V)[::, 0]), np.max(np.array(V)[::, 0])
            minY, maxY = np.min(np.array(V)[::, 1]), np.max(np.array(V)[::, 1])
            RefAreas = self.genRefAreas()
            Nx = int(self.line_Nx.text())
            Ny = int(self.line_Ny.text())
            K = float(self.line_parK.text())
            Background_dens = float(self.line_parBackground_dens.text())
            Max_dens = float(self.line_parMax_dens.text())
            dx = (maxX - minX) / 20
            dy = (maxY - minY) / 20
            # RoGrid=DT.genRoGridStandalone(boundPoints,minX-dx,maxX+dx,minY-dy,maxY+dy,Nx,Ny,K,fon=Background_dens,maxRo=Max_dens,RefAreas=RefAreas)
            V, BFG = DT.SubDivBoundsW(V, boundPoints, BFG, K, Background_dens, Max_dens, RefAreas)
            self.V, self.BoundFacesGroups = copy.deepcopy(V), copy.deepcopy(BFG)
            # self.RoGrid=RoGrid
            self.boundPoints = np.array(boundPoints, np.float32)
        except Exception as err:
            print(f"Unable to proceed subdivision: {err}")

        for i in range(len(BLTable)):
            row = BLTable[i]
            id = row[0]
            if id != -1:
                ids.append(id)
                N = int(row[1])
                k = float(row[2])
                h0 = float(row[3])
                CS = float(row[4])
                SM = float(row[5])
                point = [100, 121.123]
                sgn = float(row[6])
                sgn = 1 if sgn > 0 else -1
                BoundFacesGroup = BFG[id]
                V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroup, Sides = DT.BoundLayers(
                    V.copy(), Faces.copy(), Cells.copy(), cell_from_face, face_from_cell, NeighbourCells,
                    BoundFacesGroup.copy(), k, h0, N, point, sgn, CS, SM)
                NewBoundFacesGroups.append(NewBoundFacesGroup)
                AllSides.extend(Sides)

        V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroups, RawBoundFacesGroups = DT.AutoMergeBL(
            V, Faces, Cells, cell_from_face, face_from_cell, NeighbourCells, NewBoundFacesGroups, AllSides, 1)

        Faces, cell_from_face, NewBoundFacesGroups = DT.AddOtherBfaces(Faces, cell_from_face, NewBoundFacesGroups, BFG,
                                                                       ids)

        AllRawBoundFacesGroups = []
        for i in range(len(BFG)):
            if i in ids:
                AllRawBoundFacesGroups.append(RawBoundFacesGroups[ids.index(i)])
            else:
                AllRawBoundFacesGroups.append(BFG[i])

        ###########
        # self.boundary_faces_groups=RawBoundFacesGroups #####
        boundPoints = []
        for i in range(len(AllRawBoundFacesGroups)):
            for j in range(len(AllRawBoundFacesGroups[i])):
                p1, p2 = AllRawBoundFacesGroups[i][j]
                if not (p1 in boundPoints):
                    boundPoints.append(p1)
                if not (p2 in boundPoints):
                    boundPoints.append(p2)
        for i in range(len(boundPoints)):
            boundPoints[i] = V[boundPoints[i]]
        self.boundPoints = np.array(boundPoints, np.float32)
        #############

        self.hasBL = True
        self.BLids = ids
        self.BLMesh = {"nodes": np.array(V), "faces": np.array(Faces), "cells": np.array(Cells),
                       "cell_from_face": np.array(cell_from_face), "face_from_cell": np.array(face_from_cell),
                       "NeighbourCells": np.array(NeighbourCells), "boundary_faces_groups": NewBoundFacesGroups}
        self.BLBoundFacesGroups = AllRawBoundFacesGroups
        self.V = V
        self.glWidget.upadate_render_queue(ids=["Boundaries"])
        self.glWidget.update()

    def Triangulate(self):
        print("Triangulation started...")
        # try:
        try:
            sel_obj_id = "Mesh"
            sel_obj = self.find_item_by_id(sel_obj_id)
            self.del_from_tree(sel_obj, sel_obj_id)
        except Exception as err:
            # print(err)
            pass
        shapes = {}
        for i in range(len(self.glWidget.shapes)):
            shapes[self.glWidget.shapes[i]["id"]] = self.glWidget.shapes[i]
        CavityPoints = []
        CavityPoints_id = self.line_CavityPoints.text()
        if CavityPoints_id in shapes.keys():
            CavityPoints_id = self.get_all_shapes_id([CavityPoints_id], shapes)
            for id in CavityPoints_id:
                if shapes[id]["type"] == "point":
                    CavityPoints.append([shapes[id]["x"], shapes[id]["y"]])

        prec = 0.000000001
        start_time = time.time()
        returnDict = DT.Triang(copy.deepcopy(self.VFilled), copy.deepcopy(self.TriangBoundFacesGroups), CavityPoints,
                               prec)
        NonD = DT.CheckGridDel(returnDict["nodes"], returnDict["cells"], returnDict["NeighbourCells"], False,
                               0.00000000000000001)
        print("Non-D: ", NonD)
        print("nodes", len(returnDict["nodes"]))
        print("faces", len(returnDict["faces"]))
        print("cells", len(returnDict["cells"]))
        print("Min vol", np.min(returnDict["Cells_Volumes"]))
        if self.hasBL:
            returnDict = DT.MergeMeshAndBLMesh(returnDict, self.BLMesh, self.BoundFacesGroups, self.BLids)
        self.Mesh = returnDict
        self.Mesh["boundary_names"] = self.B_Names
        obj = {"name": "Mesh", "id": "Mesh", "type": "Mesh", "color": [1, 0, 0], "children": [],
               "parent": "PointsCloud"}
        self.AddObj(self.find_item_by_name("Children", self.find_item_by_id("PointsCloud")), obj)
        self.glWidget.shapes.append(obj)
        self.glWidget.upadate_render_queue(ids=["Mesh"])
        for i in range(len(self.glWidget.shapes)):
            if self.glWidget.shapes[i]["id"] == "PointsCloud":
                self.glWidget.shapes[i]["children"].append("Mesh")
        self.glWidget.update()

        print(f"Rate: {(time.time() - start_time) / len(self.VFilled) * 1000} s/(1k points)")
        print("Triangulation is done.")
        # for k in returnDict.keys():
        #     print(k,len(returnDict[k]))
        #     try:
        #         print(type(returnDict[k]))
        #         print(type(returnDict[k][0]))
        #         print(type(returnDict[k][0][0]))
        #     except:
        #         pass
        # except Exception as err:
        #     print("Triangulation is failed.")
        #     print(err)

    def generatePoints0(self):
        self.generatePoints(0)

    def generatePoints1(self):
        self.generatePoints(1)

    def genRefAreas(self):
        DensTable = self.read_table_data(self.DensTableWidget)
        shapes = {}
        for i in range(len(self.glWidget.shapes)):
            shapes[self.glWidget.shapes[i]["id"]] = copy.deepcopy(self.glWidget.shapes[i])
        # print("shapes",shapes)
        RefShapes = []
        for i in range(len(DensTable)):
            id, dens = DensTable[i]
            if id in shapes.keys():
                ShapesID = self.get_all_shapes_id([id], shapes)
                # print(id,ShapesID)
                B = []
                P = None
                for id in ShapesID:
                    if shapes[id]["type"] == "line" or shapes[id]["type"] == "param_line" or shapes[id][
                        "type"] == "circle" or shapes[id]["type"] == "arc" or shapes[id]["type"] == "rectangle":
                        B.append(shapes[id])
                    elif shapes[id]["type"] == "point":
                        P = [shapes[id]["x"], shapes[id]["y"]]
                if len(B) > 0 and not (P is None):
                    RefShapes.append({"shapes": B, "Dens": float(dens), "point": P})
        if len(RefShapes) > 0:
            for i in range(len(RefShapes)):
                for j in range(len(RefShapes[i]["shapes"])):
                    sh = RefShapes[i]["shapes"][j]
                    if sh["type"] == "line":
                        P = sh["points"]
                        if sh["closed"] > 0:
                            P.append(sh["points"][0])
                        # func,t1=DT.createFuncFromSeg(P,sh["rs"],NP=True)

                    elif sh["type"] == "rectangle":
                        p1 = sh["corner1"]
                        p3 = sh["corner2"]
                        p2 = [p1[0], p3[1]]
                        p4 = [p3[0], p1[1]]
                        P = [p1, p2, p3, p4, p1]
                        # R=[0,0,0,0,0]
                        # func,t1=DT.createFuncFromSeg(P,R,NP=True)

                    elif sh["type"] == "param_line":
                        func = eval(f"lambda t:[{sh['xfunc']},{sh['yfunc']}]")
                        t0 = sh["t1"]
                        t1 = sh["t2"]
                        P = []
                        for k in range(101):
                            t = t0 + (t1 - t0) * k / 100
                            P.append(func(t))
                    elif sh["type"] == "circle":
                        # print(sh["type"],sh["type"]=="circle")
                        x0, y0 = sh["centre"][0], sh["centre"][1]
                        r = sh["radius"]
                        func = lambda t, x0_=x0, y0_=y0, r_=r: [x0_ + r_ * np.cos(t), y0_ + r_ * np.sin(t)]
                        t0 = 0
                        t1 = 2 * np.pi
                        P = []
                        for k in range(101):
                            t = t0 + (t1 - t0) * k / 100
                            P.append(func(t))
                    elif sh["type"] == "arc":
                        x0, y0 = sh["centre"][0], sh["centre"][1]
                        r = sh["radius"]
                        func = lambda t, x0_=x0, y0_=y0, r_=r: [x0_ + r_ * np.sin(t), y0_ + r_ * np.cos(t)]
                        t0 = sh["phi1"]
                        t1 = sh["phi2"]
                        P = []
                        for k in range(101):
                            t = t0 + (t1 - t0) * k / 100
                            P.append(func(t))
                    # RefShapes[i]["shapes"][j]=[func,t0,t1]
                    RefShapes[i]["shapes"][j] = np.array(P, np.float32)

        if len(RefShapes) > 0:
            shps = numba.typed.List()
            Ds = []
            Pnts = []
            for i in range(len(RefShapes)):
                Ds.append(RefShapes[i]["Dens"])
                Pnts.append(RefShapes[i]["point"])
                tmp = numba.typed.List()
                for j in range(len(RefShapes[i]["shapes"])):
                    tmp.append(RefShapes[i]["shapes"][j])
                # print(tmp)
                shps.append(tmp)
            RefAreas = [shps, np.array(Ds, np.float32), np.array(Pnts, np.float32)]
        else:
            shps = numba.typed.List()
            tmp = numba.typed.List()
            tmp.append(np.array([[0, 0], [1, 1]], dtype=np.float32))
            # print(tmp)
            shps.append(tmp)
            RefAreas = [shps, np.array([0], dtype=np.float32), np.array([[0, 0.5]], dtype=np.float32)]
        # print(shps,RefAreas)
        return RefAreas

    def generatePoints(self, M):
        print(f"Points generation started in mode {M}...")
        # try:
        try:
            sel_obj_id = "PointsCloud"
            sel_obj = self.find_item_by_id(sel_obj_id)
            self.del_from_tree(sel_obj, sel_obj_id)
        except Exception as err:
            # print(err)
            pass
        Nx = int(self.line_Nx.text())
        Ny = int(self.line_Ny.text())
        K = float(self.line_parK.text())
        att = int(self.line_parAttempts.text())
        Background_dens = float(self.line_parBackground_dens.text())
        Max_dens = float(self.line_parMax_dens.text())
        Min_sample = float(self.line_parMin_sample.text())
        Max_sample = float(self.line_parMax_sample.text())

        shapes = {}
        for i in range(len(self.glWidget.shapes)):
            shapes[self.glWidget.shapes[i]["id"]] = self.glWidget.shapes[i]

        AdPnts = []
        AdPnts_id = self.line_AdPnts.text()
        if AdPnts_id in shapes.keys():
            AdPnts_id = self.get_all_shapes_id([AdPnts_id], shapes)
            for id in AdPnts_id:
                if shapes[id]["type"] == "point":
                    AdPnts.append([shapes[id]["x"], shapes[id]["y"]])

        V = copy.deepcopy(self.V)
        V.extend(AdPnts)
        minX, maxX = np.min(np.array(V)[::, 0]), np.max(np.array(V)[::, 0])
        minY, maxY = np.min(np.array(V)[::, 1]), np.max(np.array(V)[::, 1])
        dx = (maxX - minX) / 20
        dy = (maxY - minY) / 20
        RefAreas = self.genRefAreas()
        # print(RefAreas)
        # print(Min_sample,Max_sample)
        BFG = copy.deepcopy(self.BoundFacesGroups)
        BoundSubdiv = True
        RoGrid = []
        boundPoints = []
        if self.hasBL:
            # RoGrid=self.RoGrid
            BoundSubdiv = False
            BFG = copy.deepcopy(self.BLBoundFacesGroups)
            BFG_new = copy.deepcopy(self.BLBoundFacesGroups)
            V_new = []
            Vapp = []
            for i in range(len(BFG)):
                for j in range(len(BFG[i])):
                    P = BFG[i][j]
                    for k in range(2):
                        p = P[k]
                        try:
                            ind = Vapp.index(p)
                            BFG_new[i][j][k] = ind
                        except:
                            V_new.append(V[p])
                            Vapp.append(p)
                            BFG_new[i][j][k] = len(V_new) - 1
            V = V_new
            BFG = BFG_new
            boundPoints = self.boundPoints

        LV = len(V)
        # print(LV,BFG)
        if M == 0:
            VFilled, V_, BoundFacesGroups_ = DT.FillPoints2(V, minX - dx, maxX + dx, minY - dy, maxY + dy, Nx, Ny, K,
                                                            att, Background_dens, Max_dens, RefAreas, BFG, Min_sample,
                                                            Max_sample, BoundSubdiv, RoGrid, boundPoints)
        elif M == 1:
            print("Needs remake")
            # print(self.Mesh["normals"][Nx])
            # print(qwerty)
            # prec=0.0000000001
            # CavityPoints=[]
            # CavityPoints_id=self.line_CavityPoints.text()
            # if CavityPoints_id in shapes.keys():
            #     CavityPoints_id=self.get_all_shapes_id([CavityPoints_id],shapes)
            #     for id in CavityPoints_id:
            #         if shapes[id]["type"]=="point":
            #             CavityPoints.append([shapes[id]["x"],shapes[id]["y"]])
            # CavityPoints=np.array(CavityPoints)
            # VFilled=DT.FillPointsOptimised(V,copy.deepcopy(BFG),CavityPoints,prec,minX-dx,maxX+dx,minY-dy,maxY+dy,Nx,Ny,K,att,Background_dens,Max_dens,RefAreas)
            # BoundFacesGroups_=BFG
            # V_=V

        # VFilled=np.append(np.array(self.V),VFilled[LV:])

        self.VFilled = VFilled
        if not (self.hasBL):
            self.V = V_
            self.BoundFacesGroups = BoundFacesGroups_
        self.TriangBoundFacesGroups = BoundFacesGroups_
        # self.V=V
        self.glWidget.upadate_render_queue(ids=["Boundaries"])
        self.glWidget.update()
        # self.boundary_faces_groups=boundary_faces_groups
        obj = {"name": "PointsCloud", "id": "PointsCloud", "type": "PointsCloud", "color": [0, 0, 1], "children": [],
               "parent": "Boundaries"}
        self.AddObj(self.find_item_by_name("Children", self.find_item_by_id("Boundaries")), obj)
        self.glWidget.shapes.append(obj)
        self.glWidget.upadate_render_queue(ids=["PointsCloud"])
        for i in range(len(self.glWidget.shapes)):
            if self.glWidget.shapes[i]["id"] == "Boundaries":
                self.glWidget.shapes[i]["children"].append("PointsCloud")
        self.glWidget.update()
        # DT.PlotPointCloud(V,Dims=[0,0,0,0])
        print("Points generation is done.")
        # except Exception as err:
        #     print("Points generation is failed.")
        #     print(err)

    def generateBounds(self):
        print("Boundaries generation started...")
        try:
            sel_obj_id = "Boundaries"
            sel_obj = self.find_item_by_id(sel_obj_id)
            self.del_from_tree(sel_obj, sel_obj_id)
        except Exception as err:
            # print(err)
            pass
        self.B_Names = []
        BoundTable = self.read_table_data(self.tableWidget)
        shapes = {}
        for i in range(len(self.glWidget.shapes)):
            shapes[self.glWidget.shapes[i]["id"]] = copy.deepcopy(self.glWidget.shapes[i])
        V = []
        BoundFacesGroups = []
        Bounds = []
        for i in range(len(BoundTable)):
            name, id, Np, CurvMinSize, CurvMinAngle = BoundTable[i]
            try:
                CurvMinAngle = float(CurvMinAngle)
                CurvMinSize = float(CurvMinSize)
            except:
                CurvMinAngle = -1
                CurvMinSize = -1
            if id in shapes.keys():
                ShapesID = self.get_all_shapes_id([id], shapes)
                B = []
                for id in ShapesID:
                    if shapes[id]["type"] == "line" or shapes[id]["type"] == "param_line" or shapes[id][
                        "type"] == "circle" or shapes[id]["type"] == "arc" or shapes[id]["type"] == "rectangle":
                        B.append(shapes[id])
                if len(B) > 0:
                    Bounds.append({"shapes": B, "N": int(Np), "name": name, "CurvMinSize": CurvMinSize,
                                   "CurvMinAngle": CurvMinAngle})
        if len(Bounds) > 0:
            # print(Bounds)
            for i in range(len(Bounds)):
                self.B_Names.append(Bounds[i]["name"])
                Ns = [0] * len(Bounds[i]["shapes"])
                for j in range(len(Bounds[i]["shapes"])):
                    sh = Bounds[i]["shapes"][j]
                    # print(sh)
                    # print(sh["type"])
                    if sh["type"] == "line":
                        # print(1)
                        P = sh["points"]
                        if sh["closed"] > 0:
                            P.append(sh["points"][0])
                        func, t1 = DT.createFuncFromSeg(P, sh["rs"], NP=True)
                        #  print(2)
                        t0 = 0
                        L = t1
                    #  print(3)
                    elif sh["type"] == "rectangle":
                        p1 = sh["corner1"]
                        p3 = sh["corner2"]
                        p2 = [p1[0], p3[1]]
                        p4 = [p3[0], p1[1]]
                        P = [p1, p2, p3, p4, p1]
                        R = [0, 0, 0, 0, 0]
                        func, t1 = DT.createFuncFromSeg(P, R, NP=True)
                        t0 = 0
                        L = t1
                    elif sh["type"] == "param_line":
                        func = eval(f"lambda t:[{sh['xfunc']},{sh['yfunc']}]")
                        t0 = sh["t1"]
                        t1 = sh["t2"]
                        L = self.param_len(func, t0, t1)
                    elif sh["type"] == "circle":
                        # print(sh["type"],sh["type"]=="circle")
                        x0, y0 = sh["centre"][0], sh["centre"][1]
                        r = sh["radius"]
                        func = lambda t, x0_=x0, y0_=y0, r_=r: [x0_ + r_ * np.cos(t), y0_ + r_ * np.sin(t)]
                        t0 = 0
                        t1 = 2 * np.pi
                        L = 2 * np.pi * sh["radius"]
                    elif sh["type"] == "arc":
                        x0, y0 = sh["centre"][0], sh["centre"][1]
                        r = sh["radius"]
                        func = lambda t, x0_=x0, y0_=y0, r_=r: [x0_ + r_ * np.sin(t), y0_ + r_ * np.cos(t)]
                        t0 = sh["phi1"]
                        t1 = sh["phi2"]
                        L = abs(t0 - t1) * sh["radius"]
                        # print(t0,t1,face_lengths,r)
                    Ns[j] = L
                    Bounds[i]["shapes"][j] = [func, t0, t1]
                L = sum(Ns)
                for j in range(len(Bounds[i]["shapes"])):
                    Ns[j] = round(Ns[j] / L * Bounds[i]["N"])
                    if Ns[j] < 2:
                        Ns[j] = 2
                Bounds[i]["N"] = Ns[:]
            for i in range(len(Bounds)):
                for j in range(len(Bounds[i]["shapes"])):
                    if j == 0:
                        NB = True
                    else:
                        NB = False
                    f, tmin, tmax = Bounds[i]["shapes"][j]
                    N = Bounds[i]["N"][j]
                    CurvMinSize, CurvMinAngle = Bounds[i]["CurvMinSize"], Bounds[i]["CurvMinAngle"]
                    # boundary_faces_groups,V=DT.ParametricBound(f,V,boundary_faces_groups,N,tmin,tmax,closed=False,discr=20000,NB=NB)
                    BoundFacesGroups, V = DT.ParametricBoundCurv_New(f, V, BoundFacesGroups, N, tmin, tmax,
                                                                     closed=False, discr=20000, NB=NB,
                                                                     CurvMinSize=CurvMinSize, CurvMinAngle=CurvMinAngle)
            V, BoundFacesGroups = DT.FixVertexRep(V, BoundFacesGroups, 0.00000001)

            self.VRaw = copy.deepcopy(V)
            self.V = V
            self.BoundFacesGroupsRaw = copy.deepcopy(BoundFacesGroups)
            self.BoundFacesGroups = BoundFacesGroups
            obj = {"name": "Boundaries", "id": "Boundaries", "type": "Boundaries", "color": [0, 1, 0], "children": [],
                   "parent": "root"}
            self.AddObj(self.root_node, obj)
            self.glWidget.shapes.append(obj)
            self.glWidget.upadate_render_queue(ids=["Boundaries"])
            self.glWidget.update()
            self.hasBL = False
            # print(V,boundary_faces_groups)
            # print(V,boundary_faces_groups)
            # DT.PlotConstraints(V,boundary_faces_groups,Dims=[0,0,0,0])
            print("Boundaries generation is done.")
        else:
            print("Boundaries generation is failed - no suitable lines were found.")

    def param_len(self, func, t1, t2):
        N = 10000
        L = 0
        p_ = func(t1)
        for i in range(N):
            t = t1 + (t2 - t1) * i / (N - 1)
            p = func(t)
            L += ((p_[0] - p[0]) ** 2 + (p_[1] - p[1]) ** 2) ** (1 / 2)
            p_ = p
        return L

    def get_all_shapes_id(self, ShapesID, shapes):
        # print("-----",ShapesID)
        for i in range(len(ShapesID)):
            for ch in shapes[ShapesID[i]]["children"]:
                ids = self.get_all_shapes_id([ch], shapes)
                # print("ids",ids)
                ShapesID.extend(ids)
        return ShapesID

    def addRow(self, tableWidget):
        row_count = tableWidget.rowCount()
        tableWidget.insertRow(row_count)
        # tableWidget.setItem(row_count, 0, QTableWidgetItem(""))
        # tableWidget.setItem(row_count, 1, QTableWidgetItem(""))
        if tableWidget is self.BLtableWidget:
            tableWidget.setItem(row_count, 0, QTableWidgetItem(""))
            tableWidget.setItem(row_count, 1, QTableWidgetItem("10"))
            tableWidget.setItem(row_count, 2, QTableWidgetItem("1.1"))
            tableWidget.setItem(row_count, 3, QTableWidgetItem("0.01"))
            tableWidget.setItem(row_count, 4, QTableWidgetItem("1"))
            tableWidget.setItem(row_count, 5, QTableWidgetItem("1.2"))
            tableWidget.setItem(row_count, 6, QTableWidgetItem("1"))

    def read_table_data(self, tableWidget):
        rows = tableWidget.rowCount()
        columns = tableWidget.columnCount()
        data = []
        for row in range(rows):
            row_data = []
            for column in range(columns):
                item = tableWidget.item(row, column)
                if item is not None:
                    row_data.append(item.text())
                else:
                    row_data.append("")
            data.append(row_data)
        return data

    def treeMenu(self, pos):
        sel_obj_id = self.glWidget.TreeSelectedId()
        sel_obj = self.find_item_by_id(sel_obj_id)
        if sel_obj_id != "root":
            menu = QMenu()
            if sel_obj_id != "axisX" and sel_obj_id != "axisY":
                menu.addAction('Delete', lambda: self.del_from_tree(sel_obj, sel_obj_id))
                vis = self.find_vis_shape(sel_obj_id)
                vis = False if vis is None else vis
                # print(vis)
                if sel_obj_id[:5] != "group":
                    menu.addAction("Hide" if vis else "Show", lambda: self.change_visibility(sel_obj_id))
                menu.addAction("Hide/Show All", lambda: self.change_visibility_all(sel_obj_id, vis))
                if sel_obj_id == "Mesh":
                    menu.addAction("Create Selection", self.addSelectionMenu)
                    menu.addAction("Edit", self.MeshEdit)
                    menu.addAction("Display text", self.MeshText)
                if "selection" in sel_obj_id:
                    menu.addAction("Show Pointers", lambda: self.ShowPointers(sel_obj_id))
                menu.exec_(self.treeView.viewport().mapToGlobal(pos))

    def ShowPointers(self, id):
        self.glWidget.render_queue[id]["Pvis"] = not (self.glWidget.render_queue[id]["Pvis"])

    def MeshText(self):
        self.glWidget.MeshTxt = not (self.glWidget.MeshTxt)
        self.glWidget.upadate_render_queue(ids=["Mesh"])
        self.glWidget.update()

    def MeshEdit(self):
        find_closest(np.array([0, 0]), np.array([[0, 0], [0, 0]]))
        # DT.PointLocFS(np.array([0,0]),self.Mesh["nodes"],self.Mesh["cells"],self.Mesh["NeighbourCells"],0,0.000000001)
        self.glWidget.mesh_edit = True
        self.toolbar1.show()
        self.toolbar.hide()

    def addSelectionMenu(self):
        dialog = SelectionDialog(self)
        dialog.exec_()
        # self.glWidget.AddSelection("AR",Mmin=-1,Mmax=-1,Low=-1,Top=20)
        # print("AR")

    def find_vis_shape(self, id):
        vis = None
        if id != "axisX" and id != "axisY":
            for i in range(len(self.glWidget.shapes)):
                if self.glWidget.shapes[i]["id"] == id:
                    if self.glWidget.shapes[i]["type"] != "group":
                        vis = self.glWidget.render_queue[id]["visible"]
                        break
                    for ch in self.glWidget.shapes[i]["children"]:
                        vis = self.find_vis_shape(ch)
                        if not (vis is None):
                            break
        return vis

    def change_visibility_all(self, id, vis):
        if id != "axisX" and id != "axisY":
            for i in range(len(self.glWidget.shapes)):
                if self.glWidget.shapes[i]["id"] == id:
                    I = i
                    for ch in self.glWidget.shapes[i]["children"]:
                        self.change_visibility_all(ch, vis)
                    break
            if self.glWidget.shapes[I]["type"] != "group":
                self.glWidget.render_queue[id]["visible"] = not (vis)
            self.glWidget.update()

    def change_visibility(self, id):
        self.glWidget.render_queue[id]["visible"] = not (self.glWidget.render_queue[id]["visible"])
        self.glWidget.update()

    def del_from_tree(self, obj, obj_id):
        parent = obj.parent()
        if parent:
            parent.removeRow(obj.row())
        else:
            obj.model().removeRow(obj.row())
        # print(self.glWidget.shapes)
        self.del_from_dicts(obj_id)
        # print(self.glWidget.shapes)
        self.glWidget.update()

    def del_from_dicts(self, id):
        # print(id)
        for i in range(len(self.glWidget.shapes)):
            if self.glWidget.shapes[i]["id"] == id:
                ch_ids = self.glWidget.shapes[i]["children"][:]
                for ch in ch_ids:
                    self.del_from_dicts(ch)
                break
        for i in range(len(self.glWidget.shapes)):
            if self.glWidget.shapes[i]["id"] == id:
                self.glWidget.shapes.pop(i)
                break
        for i in range(len(self.glWidget.shapes)):
            try:
                self.glWidget.shapes[i]["children"].pop(self.glWidget.shapes[i]["children"].index(id))
            except:
                pass
        try:
            # print("rq",id)
            if id in self.glWidget.render_queue.keys():
                buffer_id = self.glWidget.render_queue[id]["points_vbo"][0]
                if not (buffer_id is None):
                    # print("DelBuf",buffer_id)
                    glDeleteBuffers(1, [buffer_id])
                buffer_id = self.glWidget.render_queue[id]["faces_vbo"][0]
                if not (buffer_id is None):
                    # print("DelBuf",buffer_id)
                    glDeleteBuffers(1, [buffer_id])
                buffer_id = self.glWidget.render_queue[id]["tri_vbo"][0]
                if not (buffer_id is None):
                    # print("DelBuf",buffer_id)
                    glDeleteBuffers(1, [buffer_id])
            self.glWidget.render_queue.pop(id)
        except:
            pass

    def setupModelData(self):
        # Добавление корневого элемента
        self.treeModel.itemChanged.connect(self.on_item_changed)
        self.root_node = self.treeModel.invisibleRootItem()
        id_item = QStandardItem("id")
        id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
        i_item = QStandardItem("root")
        i_item.setFlags(i_item.flags() & ~Qt.ItemIsEditable)
        id_item.appendRow(i_item)
        self.root_node.appendRow(id_item)

        self.treeModel.setHorizontalHeaderLabels([' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '])
        for i in range(8):
            self.treeView.setColumnWidth(i, 250)
            # self.treeView.resizeColumnToContents(i)
        for i in range(1, 8):
            self.treeView.setColumnWidth(i, 30)

        self.AddObj(self.root_node, {"name": "AxisX", "id": "axisX", "type": "axisX", "children": [], "parent": "root"})
        self.AddObj(self.root_node, {"name": "AxisY", "id": "axisY", "type": "axisY", "children": [], "parent": "root"})
        # self.treeView.expandAll()  # Развернуть все узлы

    def save_shape(self):
        if self.glWidget.current_shape["type"] != "":
            self.glWidget.shapes.append(self.glWidget.current_shape)
            self.glWidget.upadate_render_queue(ids=[self.glWidget.current_shape["id"]])
            item = self.root_node
            if self.glWidget.current_shape["parent"] != "root":
                for i in range(len(self.glWidget.shapes)):
                    if self.glWidget.shapes[i]["id"] == self.glWidget.current_shape["parent"]:
                        self.glWidget.shapes[i]["children"].append(self.glWidget.current_shape["id"])
                        break
                item = self.find_item_by_id(self.glWidget.current_shape["parent"])
                item = self.find_item_by_name("Children", item)
            self.AddObj(item, self.glWidget.current_shape)
        self.glWidget.current_shape = {"name": "", "color": [0, 0, 0], "id": "", "type": "", "children": [],
                                       "parent": ""}
        self.glWidget.update()

    def on_item_changed(self, item):
        if not self.treeView.dragInProgress:
            id_item = self.find_item_by_name_norec("id", parent=item)
            if id_item is None:
                c = item.column()
                r = item.row()
                parent_item = item.parent()
                parent_item_text = parent_item.text()
                gprent_item = parent_item.parent().parent()
                id_item = self.find_item_by_name_norec("id", parent=gprent_item)
                id = id_item.child(0, 0).text()
                for i in range(len(self.glWidget.shapes)):
                    if self.glWidget.shapes[i]["id"] == id:
                        if parent_item_text == "points":
                            self.glWidget.shapes[i][parent_item_text][r][c // 2] = float(item.text())
                        elif parent_item_text == "centre" or parent_item_text == "corner1" or parent_item_text == "corner2":
                            self.glWidget.shapes[i][parent_item_text][c // 2] = float(item.text())
                        elif parent_item_text == "color":
                            self.glWidget.shapes[i][parent_item_text][c] = float(item.text())
                        elif parent_item_text == "rs":
                            self.glWidget.shapes[i][parent_item_text][r] = float(item.text())
                        elif parent_item_text == "radius" or parent_item_text == "x" or parent_item_text == "y" or parent_item_text == "phi1" or parent_item_text == "phi2" or parent_item_text == "t1" or parent_item_text == "t2":
                            self.glWidget.shapes[i][parent_item_text] = float(item.text())
                        elif parent_item_text == "closed":
                            self.glWidget.shapes[i][parent_item_text] = int(item.text())
                        elif parent_item_text == "xfunc" or parent_item_text == "yfunc":
                            self.glWidget.shapes[i][parent_item_text] = item.text()
                        else:
                            print(f"unknown param: id {id}, parent_item_text {parent_item_text}, (r,c) ({r},{c})")
                        # print(f"id {id}, parent_item_text {parent_item_text}, (r,c) ({r},{c})")
                        self.glWidget.upadate_render_queue(ids=[id])
                        self.glWidget.update()
                        break
            else:
                id = id_item.child(0, 0).text()
                for i in range(len(self.glWidget.shapes)):
                    if self.glWidget.shapes[i]["id"] == id:
                        self.glWidget.shapes[i]["name"] = item.text()
            # new_value = item.text()
            # print(f"new value '{new_value}'")

    def find_item_by_id(self, text, parent=None):
        if parent is None:
            parent = self.root_node

        for row in range(parent.rowCount()):
            for column in range(parent.columnCount()):
                item = parent.child(row, column)
                if not (item is None):
                    if item.text() == text:
                        if not (item.parent() is None):
                            if item.parent().text() == "id":
                                return item.parent().parent()
                    # Рекурсивный поиск в дочерних элементах
                    if item.hasChildren():
                        result = self.find_item_by_id(text, item)
                        if result is not None:
                            return result
        return None

    def find_item_by_name(self, text, parent=None):
        if parent is None:
            parent = self.root_node

        for row in range(parent.rowCount()):
            for column in range(parent.columnCount()):
                item = parent.child(row, column)
                if not (item is None):
                    if item.text() == text:
                        return item
                    # Рекурсивный поиск в дочерних элементах
                    if item.hasChildren():
                        result = self.find_item_by_name(text, item)
                        if result is not None:
                            return result
        return None

    def find_item_by_name_norec(self, text, parent=None):
        if parent is None:
            parent = self.root_node

        for row in range(parent.rowCount()):
            for column in range(parent.columnCount()):
                item = parent.child(row, column)
                if not (item is None):
                    if item.text() == text:
                        return item
        return None

    def draw_circle(self):
        self.glWidget.mode = 'circle'

    def draw_rectangle(self):
        self.glWidget.mode = 'rectangle'

    def draw_line(self):
        self.glWidget.mode = 'line'

    def draw_point(self):
        self.glWidget.mode = 'point'

    def draw_param_line(self):
        self.glWidget.mode = 'param_line'
        parent = self.glWidget.TreeSelectedId()
        id = self.glWidget.IDs["param_line"]
        id = "param_line" + str(id)
        self.glWidget.IDs["param_line"] += 1
        self.glWidget.current_shape = {"name": id, "color": [0, 0, 0], "id": id, "type": "param_line", "xfunc": "t**2",
                                       "yfunc": "t", "t1": 0, "t2": 1, "children": [], "parent": parent}
        self.save_shape()

    def draw_arc(self):
        self.glWidget.mode = 'arc'

    def create_button_context_menu(self, actions):
        menu = QMenu()
        for a in actions:
            draw_circle_action = menu.addAction(a[0])
            draw_circle_action.triggered.connect(a[1])
        return menu

    def button_press_event_generator(self, actions):
        def button_mouse_press_event(event):
            if event.button() == Qt.RightButton:
                menu = self.create_button_context_menu(actions[1:])
                menu.exec_(event.globalPos())
            else:
                actions[0][1]()

        return button_mouse_press_event

    def AddObj(self, parent, obj):
        obj_type = obj["type"]
        obj_item = QStandardItem(obj["name"])
        obj_item.setFlags(obj_item.flags() | Qt.ItemIsEditable)
        properties_item = QStandardItem("Prop")
        properties_item.setFlags(properties_item.flags() & ~Qt.ItemIsEditable)
        type_item = QStandardItem("type")
        type_item.setFlags(type_item.flags() & ~Qt.ItemIsEditable)
        type_l = QStandardItem(obj_type)
        type_l.setFlags(type_l.flags() & ~Qt.ItemIsEditable)
        type_item.appendRow(type_l)
        Children_item = QStandardItem("Children")
        Children_item.setFlags(Children_item.flags() & ~Qt.ItemIsEditable)
        color_item = QStandardItem("color")
        color_item.setFlags(color_item.flags() & ~Qt.ItemIsEditable)
        id_item = QStandardItem("id")
        id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
        id = obj["id"]
        i_item = QStandardItem(id)
        i_item.setFlags(i_item.flags() & ~Qt.ItemIsEditable)
        id_item.appendRow(i_item)
        if obj_type == "line":
            points_item = QStandardItem("points")
            points_item.setFlags(points_item.flags() & ~Qt.ItemIsEditable)

            points = obj["points"]
            for point in points:
                x_label = QStandardItem("x")
                x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
                x_item = QStandardItem(str(point[0]))
                x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)

                y_label = QStandardItem("y")
                y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
                y_item = QStandardItem(str(point[1]))
                y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
                points_item.appendRow([x_label, x_item, y_label, y_item])

            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            closed_item = QStandardItem("closed")
            closed_item.setFlags(closed_item.flags() & ~Qt.ItemIsEditable)
            cl_item = QStandardItem(str(obj["closed"]))
            cl_item.setFlags(cl_item.flags() | Qt.ItemIsEditable)
            closed_item.appendRow(cl_item)

            rs_item = QStandardItem("rs")
            rs_item.setFlags(rs_item.flags() & ~Qt.ItemIsEditable)
            rs = obj["rs"]
            for r in rs:
                r_item = QStandardItem(str(r))
                r_item.setFlags(r_item.flags() | Qt.ItemIsEditable)
                rs_item.appendRow(r_item)

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(points_item)
            properties_item.appendRow(closed_item)
            properties_item.appendRow(rs_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "rectangle":
            corner1_item = QStandardItem("corner1")
            corner1_item.setFlags(corner1_item.flags() & ~Qt.ItemIsEditable)
            corner2_item = QStandardItem("corner2")
            corner2_item.setFlags(corner2_item.flags() & ~Qt.ItemIsEditable)

            corner1 = obj["corner1"]
            x_label = QStandardItem("x")
            x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
            x_item = QStandardItem(str(corner1[0]))
            x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)
            y_label = QStandardItem("y")
            y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
            y_item = QStandardItem(str(corner1[1]))
            y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
            corner1_item.appendRow([x_label, x_item, y_label, y_item])

            corner2 = obj["corner2"]
            x_label = QStandardItem("x")
            x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
            x_item = QStandardItem(str(corner2[0]))
            x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)
            y_label = QStandardItem("y")
            y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
            y_item = QStandardItem(str(corner2[1]))
            y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
            corner2_item.appendRow([x_label, x_item, y_label, y_item])

            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(corner1_item)
            properties_item.appendRow(corner2_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "circle":
            centre_item = QStandardItem("centre")
            centre_item.setFlags(centre_item.flags() & ~Qt.ItemIsEditable)
            radius_item = QStandardItem("radius")
            radius_item.setFlags(radius_item.flags() & ~Qt.ItemIsEditable)

            centre = obj["centre"]
            x_label = QStandardItem("x")
            x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
            x_item = QStandardItem(str(centre[0]))
            x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)
            y_label = QStandardItem("y")
            y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
            y_item = QStandardItem(str(centre[1]))
            y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
            centre_item.appendRow([x_label, x_item, y_label, y_item])

            radius = obj["radius"]
            r_item = QStandardItem(str(radius))
            r_item.setFlags(r_item.flags() | Qt.ItemIsEditable)
            radius_item.appendRow(r_item)

            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(centre_item)
            properties_item.appendRow(radius_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "arc":
            centre_item = QStandardItem("centre")
            centre_item.setFlags(centre_item.flags() & ~Qt.ItemIsEditable)
            radius_item = QStandardItem("radius")
            radius_item.setFlags(radius_item.flags() & ~Qt.ItemIsEditable)

            centre = obj["centre"]
            x_label = QStandardItem("x")
            x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
            x_item = QStandardItem(str(centre[0]))
            x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)
            y_label = QStandardItem("y")
            y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
            y_item = QStandardItem(str(centre[1]))
            y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
            centre_item.appendRow([x_label, x_item, y_label, y_item])

            radius = obj["radius"]
            r_item = QStandardItem(str(radius))
            r_item.setFlags(r_item.flags() | Qt.ItemIsEditable)
            radius_item.appendRow(r_item)

            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            phi1_item = QStandardItem("phi1")
            phi1_item.setFlags(phi1_item.flags() & ~Qt.ItemIsEditable)
            phi1 = obj["phi1"]
            p1_item = QStandardItem(str(phi1))
            p1_item.setFlags(p1_item.flags() | Qt.ItemIsEditable)
            phi1_item.appendRow(p1_item)

            phi2_item = QStandardItem("phi2")
            phi2_item.setFlags(phi2_item.flags() & ~Qt.ItemIsEditable)
            phi2 = obj["phi2"]
            p2_item = QStandardItem(str(phi2))
            p2_item.setFlags(p2_item.flags() | Qt.ItemIsEditable)
            phi2_item.appendRow(p2_item)

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(centre_item)
            properties_item.appendRow(radius_item)
            properties_item.appendRow(phi1_item)
            properties_item.appendRow(phi2_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "param_line":
            xfunc_item = QStandardItem("xfunc")
            xfunc_item.setFlags(xfunc_item.flags() & ~Qt.ItemIsEditable)
            xfunc = obj["xfunc"]
            xf_item = QStandardItem(str(xfunc))
            xf_item.setFlags(xf_item.flags() | Qt.ItemIsEditable)
            xfunc_item.appendRow(xf_item)

            yfunc_item = QStandardItem("yfunc")
            yfunc_item.setFlags(yfunc_item.flags() & ~Qt.ItemIsEditable)
            yfunc = obj["yfunc"]
            yf_item = QStandardItem(str(yfunc))
            yf_item.setFlags(yf_item.flags() | Qt.ItemIsEditable)
            yfunc_item.appendRow(yf_item)

            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            phi1_item = QStandardItem("t1")
            phi1_item.setFlags(phi1_item.flags() & ~Qt.ItemIsEditable)
            phi1 = obj["t1"]
            p1_item = QStandardItem(str(phi1))
            p1_item.setFlags(p1_item.flags() | Qt.ItemIsEditable)
            phi1_item.appendRow(p1_item)

            phi2_item = QStandardItem("t2")
            phi2_item.setFlags(phi2_item.flags() & ~Qt.ItemIsEditable)
            phi2 = obj["t2"]
            p2_item = QStandardItem(str(phi2))
            p2_item.setFlags(p2_item.flags() | Qt.ItemIsEditable)
            phi2_item.appendRow(p2_item)

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(xfunc_item)
            properties_item.appendRow(yfunc_item)
            properties_item.appendRow(phi1_item)
            properties_item.appendRow(phi2_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "point":
            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            x = obj["x"]
            y = obj["y"]
            x_label = QStandardItem("x")
            x_label.setFlags(x_label.flags() & ~Qt.ItemIsEditable)
            x_item = QStandardItem(str(x))
            x_item.setFlags(x_item.flags() | Qt.ItemIsEditable)
            x_label.appendRow(x_item)

            y_label = QStandardItem("y")
            y_label.setFlags(y_label.flags() & ~Qt.ItemIsEditable)
            y_item = QStandardItem(str(y))
            y_item.setFlags(y_item.flags() | Qt.ItemIsEditable)
            y_label.appendRow(y_item)

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            properties_item.appendRow(x_label)
            properties_item.appendRow(y_label)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "group":
            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "axis":
            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "axisX":
            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "axisY":
            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "Boundaries":
            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "PointsCloud":
            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "Mesh":
            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)
        elif obj_type == "selection":
            color = obj["color"]
            c1_item = QStandardItem(str(color[0]))
            c1_item.setFlags(c1_item.flags() | Qt.ItemIsEditable)
            c2_item = QStandardItem(str(color[1]))
            c2_item.setFlags(c2_item.flags() | Qt.ItemIsEditable)
            c3_item = QStandardItem(str(color[2]))
            c3_item.setFlags(c3_item.flags() | Qt.ItemIsEditable)
            color_item.appendRow([c1_item, c2_item, c3_item])

            obj_item.appendRow(id_item)
            obj_item.appendRow(Children_item)
            properties_item.appendRow(type_item)
            properties_item.appendRow(color_item)
            obj_item.appendRow(properties_item)
            parent.appendRow(obj_item)


class CustomTableWidget(QTableWidget):
    def __init__(self, row=0, col=0, parent=None):
        # print(parent,row,col)
        super(CustomTableWidget, self).__init__(row, col, parent)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setDragDropOverwriteMode(False)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)  # Изменено для ручного управления
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.openTableContextMenu)

    def openTableContextMenu(self, position):
        menu = QMenu()
        menu.addAction("Delete row", self.removeSelectedRows)
        menu.exec_(self.viewport().mapToGlobal(position))

    def removeSelectedRows(self):
        selectedRows = self.selectionModel().selectedRows()
        for index in sorted(selectedRows, reverse=True):
            self.removeRow(index.row())

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist"):
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist"):
            event.setDropAction(Qt.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist"):
            sourceRow = self.currentRow()
            targetRow = self.rowAt(event.pos().y())
            if targetRow == -1:
                targetRow = self.rowCount() - 1

            if sourceRow != targetRow:
                rowData = []
                for column in range(self.columnCount()):
                    item = self.item(sourceRow, column)
                    if item:
                        rowData.append(item.text())
                    else:
                        rowData.append("")

                self.removeRow(sourceRow)
                self.insertRow(targetRow)

                for column, text in enumerate(rowData):
                    self.setItem(targetRow, column, QTableWidgetItem(text))

            event.accept()
        else:
            event.ignore()


@numba.njit(parallel=True)
def find_closest(p, Nodes):
    bs = 100000
    N = len(Nodes) // bs
    if N * bs != len(Nodes):
        N = N + 1
    res = np.ones((N, 2), np.float32) * 9999999999999
    for i in numba.prange(N):
        for j in range(len(Nodes[i * bs:(i + 1) * bs])):
            d = (Nodes[i * bs:(i + 1) * bs][j][0] - p[0]) ** 2 + (Nodes[i * bs:(i + 1) * bs][j][1] - p[1]) ** 2
            if d < res[i][0]:
                res[i][0] = d
                res[i][1] = i * bs + j
    mi = res[0][1]
    d = res[0][0]
    for i in range(1, N):
        if d > res[i][0]:
            d = res[i][0]
            mi = res[i][1]
    return int(mi), d ** (1 / 2)

import sys
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())