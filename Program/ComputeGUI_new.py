import sys

from PyQt5.QtCore import Qt, pyqtSignal,QObject
import json
import ujson as json
import threading
import copy
import orjson
import numba
import time
import numpy as np
from pathlib import Path
from PyQt5.QtWidgets import (QToolBar, QHBoxLayout, QGroupBox, QTableWidget, QTableWidgetItem, QHeaderView,
                             QAbstractItemView, QComboBox, QMainWindow, QMenu, QDialog, QPushButton, QLabel, QFileDialog,
                             QApplication, QWidget, QLineEdit, QVBoxLayout, QCheckBox, QScrollArea, QGridLayout)

import Compute_new as Compute
import ComputeVisualization_new as ComputeVisualization
ComputeVisualization.module_init()
PROGRAM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PROGRAM_DIR.parent
DEFAULT_IMAGE_DIR = str(PROJECT_DIR/"Images")
DEFAULT_CONFIG_PATH = (PROJECT_DIR/"Compute Configs"/"default_compute_config.cfg").as_posix()

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.initUI()
        self.GUIEmitter=GUIEmitter()
        self.GUIEmitter.data_generated.connect(self.update_text_data)
        self.UpdateEmitter = UpdateEmitter()
        self.UpdateEmitter.data_changed.connect(self.update_on_change_receiver)

    def update_text_data(self, time, dt, iter, residual, compute_time):
        self.gui_cur_time.set_text(time)
        self.gui_cur_dt.set_text(dt)
        self.gui_cur_iter.set_text(iter)
        self.gui_cur_residual.set_text(residual)
        self.gui_cur_compute_time.set_text(compute_time)

    def update_on_change_receiver(self, key):
        color = "red"
        if key == "stop_computation" or key == "computation_stopped" or key == "pause_computation":
            if session_parameters_dict["computation_stopped"]:
                color = "red"
            elif session_parameters_dict["stop_computation"] or session_parameters_dict["pause_computation"]:
                color = "yellow"
            else:
                color = "green"
            self.indicator_compute.setStyleSheet(f"border-radius: 10px; background-color: {color};")
        elif key == "image_saving_working":
            if session_parameters_dict["image_saving_working"]:
                color = "green"
            else:
                color = "red"
            self.indicator_image_capture.setStyleSheet(f"border-radius: 10px; background-color: {color};")
        elif key=="expr_result":
            self.update_expressions_result_table()

    def update_expressions_result_table(self):
        global session_parameters_dict
        iter=session_parameters_dict["expr_result"]["iter"]
        if len(iter)>0:
            time=session_parameters_dict["expr_result"]["time"]
            data=np.array(session_parameters_dict["expr_result"]["data"])
            names=[session_parameters_dict["expr_result"]["table"][i][0] for i in range(len(session_parameters_dict["expr_result"]["table"]))]
            self.table_expressions_result.setRowCount(len(iter))
            self.table_expressions_result.setColumnCount(2+len(names))
            self.table_expressions_result.setHorizontalHeaderLabels(["Iter", "Time"]+names)
            self.set_table_col_data(self.table_expressions_result, 0, iter)
            self.set_table_col_data(self.table_expressions_result, 1, time)
            for i in range(len(data[0])):
                self.set_table_col_data(self.table_expressions_result, i+2, data[...,i])
            #self.set_table_data(self.table_expressions_result, )


    def spawn_open_cfg_dialog(self):
        dialog = OpenConfigDialog(self)
        dialog.exec_()

    def spawn_save_cfg_dialog(self):
        dialog = SaveConfigDialog(self)
        dialog.exec_()
    def spawn_mesh_import_dialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        file_path, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                   "Mesh Files (*.json);;All Files (*)", options=options)
        if file_path:
            self.gui_line_mesh_file.set_text(file_path)
            import_mesh(file_path)
            saveable_parameters_dict["mesh"]=file_path
            enforce_mesh_gui_consistency()
            self.set_computation_parameters_gui()

    def initUI(self):
        self.statusBar = self.statusBar()
        self.toolbar = QToolBar("Toolbar")
        self.addToolBar(Qt.TopToolBarArea, self.toolbar)


        self.open_config_button = QPushButton("Open Config")
        self.open_config_button.clicked.connect(self.spawn_open_cfg_dialog)
        self.toolbar.addWidget(self.open_config_button)
        self.config_line=QLineEdit(session_parameters_dict["config_name"])
        self.toolbar.addWidget(self.config_line)
        self.save_config_button = QPushButton("Save Config")
        self.save_config_button.clicked.connect(self.spawn_save_cfg_dialog)
        self.toolbar.addWidget(self.save_config_button)



        self.create_main_panel()

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.main_panel)
        self.setCentralWidget(self.scroll_area)

        self.set_gui_visibility()
        self.set_computation_parameters_gui()

        self.statusBar.setStyleSheet("background-color: #f0f0f0;")
        self.main_panel.setStyleSheet("background-color: #f0f0f0;")
        self.setWindowTitle("Computation GUI")



    def create_main_panel(self):

        self.main_panel = QWidget()
        panelLayout = QVBoxLayout()


        hbox_mesh_file = QHBoxLayout()
        self.gui_line_mesh_file = LabelWithInputLine("Mesh file", "file", event=lambda : self.save_input("mesh", "str"))
        hbox_mesh_file.addWidget(self.gui_line_mesh_file)
        self.browse_mesh_file_button = QPushButton("Browse")
        self.browse_mesh_file_button.clicked.connect(self.spawn_mesh_import_dialog)
        hbox_mesh_file.addWidget(self.browse_mesh_file_button)
        panelLayout.addLayout(hbox_mesh_file)



        self.gui_multi_flow = LabelWithCheckBox("Multicomponent flow", False, False, event=[self.set_gui_visibility, lambda: self.save_input("multicomponent_flow"),self.enforce_parameter_consistency, self.set_computation_parameters_gui])
        panelLayout.addWidget(self.gui_multi_flow)



        self.gui_num_of_components = LabelWithInputLine("Component num.", "2", event=[lambda: self.save_input("num_of_components", "int"), self.enforce_parameter_consistency, self.set_computation_parameters_gui])
        panelLayout.addWidget(self.gui_num_of_components)

        self.gui_dim_values_mc=LabelWithCheckBox("Dimensional values", True, True)
        panelLayout.addWidget(self.gui_dim_values_mc)



        self.gui_dim_values = LabelWithCheckBox("Dimensional values", False, False, event=[self.set_gui_visibility, lambda: self.save_input("dim_values")])
        panelLayout.addWidget(self.gui_dim_values)
        self.gui_ref_ro = LabelWithInputLine("Ref. ro", "1.2", event=lambda: self.save_input("ref_ro", "float"))
        panelLayout.addWidget(self.gui_ref_ro)
        self.gui_ref_p = LabelWithInputLine("Ref. p", "101000", event=lambda: self.save_input("ref_p", "float"))
        panelLayout.addWidget(self.gui_ref_p)
        self.gui_mu = LabelWithInputLine("mu", "??", event=lambda: self.save_input("mu", "float"))
        panelLayout.addWidget(self.gui_mu)

        self.gui_rk_method= LabelWithComboBox("Time integration RK method", ["SSP-RK(1,1)", "SSP-RK(2,2)", "JST-2", "SSP-RK(3,3)", "JST-3", "JST-4", "JST-5"], event=[lambda: self.save_input("rk_method")])
        panelLayout.addWidget(self.gui_rk_method)

        self.gui_conv_solver=LabelWithComboBox("Conv. solver",["Roe", "Exact Godunov"], event=[self.set_gui_visibility, lambda: self.save_input("conv_solver")])
        panelLayout.addWidget(self.gui_conv_solver)

        self.gui_entropy_fix = LabelWithComboBox("Entropy fix", ["Harten-Hyman1", "Harten-Hyman2", "Turkel", "No"], event=[self.set_gui_visibility, lambda: self.save_input("entropy_fix")])
        panelLayout.addWidget(self.gui_entropy_fix)

        self.gui_low_mach = LabelWithCheckBox("Low Mach", False, False, event=lambda: self.save_input("low_mach"))
        panelLayout.addWidget(self.gui_low_mach)
        self.gui_low_mach_m0 = LabelWithInputLine("M0", "0.05", event=lambda: self.save_input("low_mach_m0", "float"))
        panelLayout.addWidget(self.gui_low_mach_m0)


        self.gui_vl = LabelWithInputLine("vl", "0.1", event=lambda: self.save_input("turkel_vl", "float"))
        panelLayout.addWidget(self.gui_vl)
        self.gui_vnl = LabelWithInputLine("vnl", "0.2", event=lambda: self.save_input("turkel_vnl", "float"))
        panelLayout.addWidget(self.gui_vnl)

        self.gui_vacuum_resolver = LabelWithCheckBox("Vacuum resolver", True, False, event=lambda: self.save_input("vacuum_resolver"))
        panelLayout.addWidget(self.gui_vacuum_resolver)
        self.gui_p_tol = LabelWithInputLine("P tol.", "??", event=lambda: self.save_input("godunov_p_tol", "float"))
        panelLayout.addWidget(self.gui_p_tol)
        self.gui_p_max_iter = LabelWithInputLine("P max iter.", "??", event=lambda: self.save_input("godunov_p_iter", "float"))
        panelLayout.addWidget(self.gui_p_max_iter)

        self.gui_viscid_flow = LabelWithCheckBox("Viscid flow", False, False, event=[self.set_gui_visibility, lambda: self.save_input("viscid_flow")])
        panelLayout.addWidget(self.gui_viscid_flow)
        self.gui_modified_visc_stress_tensor = LabelWithCheckBox("Modified visc. stress tensor", False, False, event=lambda: self.save_input("modified_visc_stress_tensor"))
        panelLayout.addWidget(self.gui_modified_visc_stress_tensor)

        self.boundaries_group_box=QGroupBox("Boundaries & Conditions")
        boundaries_group_layout = QVBoxLayout()

        self.table_bound_cond = CustomTableWidget(parent=self, row=0, col=5, num_col=False, mutable=True, fixed_rows=False, min_rows=1, event=lambda: self.save_input("table_bound_cond"))
        self.table_bound_cond.setHorizontalHeaderLabels(["Type", "ro", "u", "v", "p"])
        header = self.table_bound_cond.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        boundaries_group_layout.addWidget(self.table_bound_cond)

        self.table_cond_assignment = CustomTableWidget(parent=self, row=0, col=2, num_col=False, mutable=False, fixed_rows=True, event=lambda: self.save_input("table_cond_assignment", "int"))
        self.table_cond_assignment.setHorizontalHeaderLabels(["Bound. name", "Condition №"])
        header = self.table_cond_assignment.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        boundaries_group_layout.addWidget(self.table_cond_assignment)

        self.boundaries_group_box.setLayout(boundaries_group_layout)
        panelLayout.addWidget(self.boundaries_group_box)

        self.gui_calculate_expressions = LabelWithCheckBox("Calculate expressions", True, False, event=[self.set_gui_visibility, lambda: self.save_input("calculate_expressions")])
        panelLayout.addWidget(self.gui_calculate_expressions)

        self.expressions_group_box = QGroupBox("Expressions")
        expressions_group_layout = QVBoxLayout()

        self.label_pre_expressions = QLabel("Pre-compute expressions")
        expressions_group_layout.addWidget(self.label_pre_expressions)
        self.table_pre_expressions = CustomTableWidget(parent=self, row=0, col=3, num_col=False, mutable=True, fixed_rows=False, event=lambda: self.save_input("table_pre_expressions"))
        self.table_pre_expressions.setHorizontalHeaderLabels(["Name", "Expr.","Visible"])
        header = self.table_pre_expressions.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        expressions_group_layout.addWidget(self.table_pre_expressions)

        self.label_line_integrals=QLabel("Line integrals")
        expressions_group_layout.addWidget(self.label_line_integrals)
        self.table_expressions = CustomTableWidget(parent=self, row=0, col=6, num_col=False, mutable=True, fixed_rows=False, event=lambda: self.save_input("table_expressions"))
        self.table_expressions.setHorizontalHeaderLabels(["Name", "Type", "Bound. №", "Line expr.", "Expr.", "Visible"])
        header = self.table_expressions.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        expressions_group_layout.addWidget(self.table_expressions)

        self.label_post_expressions = QLabel("Post-compute expressions")
        expressions_group_layout.addWidget(self.label_post_expressions)
        self.table_post_expressions = CustomTableWidget(parent=self, row=0, col=3, num_col=False, mutable=True,fixed_rows=False,event=lambda: self.save_input("table_post_expressions"))
        self.table_post_expressions.setHorizontalHeaderLabels(["Name", "Expr.", "Visible"])
        header = self.table_post_expressions.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        expressions_group_layout.addWidget(self.table_post_expressions)

        self.label_expressions_result = QLabel("Expressions result")
        expressions_group_layout.addWidget(self.label_expressions_result)
        self.table_expressions_result = CustomTableWidget(parent=self, row=0, col=3, num_col=False, mutable=False, fixed_rows=True, event=None)
        self.table_expressions_result.setHorizontalHeaderLabels(["Iter", "Time"])
        header = self.table_expressions_result.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        expressions_group_layout.addWidget(self.table_expressions_result)

        self.expressions_group_box.setLayout(expressions_group_layout)
        panelLayout.addWidget(self.expressions_group_box)


        self.gas_prop_group_box = QGroupBox("Gas prop.")
        gas_prop_group_layout = QVBoxLayout()

        self.table_gas_prop = CustomTableWidget(parent=self, row=0, col=2, num_col=False, mutable=False, fixed_rows=True, event=lambda: self.save_input("table_gas_prop", "float"))
        self.table_gas_prop.setHorizontalHeaderLabels(["g", "mu"])
        header = self.table_gas_prop.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        gas_prop_group_layout.addWidget(self.table_gas_prop)

        self.gui_g = LabelWithInputLine("g", "1.4", event=lambda: self.save_input("g", "float"))
        gas_prop_group_layout.addWidget(self.gui_g)

        self.gui_dyn_visc = LabelWithInputLine("Dyn. visc.", "??", event=lambda: self.save_input("dyn_visc", "float"))
        gas_prop_group_layout.addWidget(self.gui_dyn_visc)

        self.gui_dyn_bulk_visc = LabelWithInputLine("Dyn. bulk visc.", "??", event=lambda: self.save_input("dyn_bulk_visc", "float"))
        gas_prop_group_layout.addWidget(self.gui_dyn_bulk_visc)

        self.gui_thermal_cond = LabelWithInputLine("Thermal cond.", "??", event=lambda: self.save_input("therm_cond", "float"))
        gas_prop_group_layout.addWidget(self.gui_thermal_cond)

        self.gas_prop_group_box.setLayout(gas_prop_group_layout)
        panelLayout.addWidget(self.gas_prop_group_box)



        self.initial_values_group_box = QGroupBox("Initial values")
        initial_values_group_layout = QVBoxLayout()

        self.gui_load_init_values = LabelWithCheckBox("Load init. values", False, False, event=[self.set_gui_visibility, lambda: self.save_input("load_init_values")])
        initial_values_group_layout.addWidget(self.gui_load_init_values)

        self.gui_use_previous_result = LabelWithCheckBox("Use previous result", False, False, event=[self.set_gui_visibility,lambda: self.save_input("use_previous_result")])
        initial_values_group_layout.addWidget(self.gui_use_previous_result)

        self.gui_value_interpolation = LabelWithCheckBox("Value interpolation", False, False, event=lambda: self.save_input("value_interpolation"))
        initial_values_group_layout.addWidget(self.gui_value_interpolation)

        hbox_load_init_values = QHBoxLayout()
        self.gui_line_load_init_values = LabelWithInputLine("Result file", "file", event=lambda: self.save_input("init_values_file", "str"))
        hbox_load_init_values.addWidget(self.gui_line_load_init_values)
        self.load_init_values_browse_button = QPushButton("Browse")
        self.load_init_values_browse_button.clicked.connect(self.spawn_import_result_dialog)
        hbox_load_init_values.addWidget(self.load_init_values_browse_button)

        initial_values_group_layout.addLayout(hbox_load_init_values)

        self.table_ro_init = CustomTableWidget(parent=self, row=0, col=1, num_col=False, mutable=False, fixed_rows=True, event=lambda: self.save_input("table_ro_init", "float"))
        self.table_ro_init.setHorizontalHeaderLabels(["ro"])
        header = self.table_ro_init.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        initial_values_group_layout.addWidget(self.table_ro_init)

        self.gui_ro0 = LabelWithInputLine("ro init.", "??", event=lambda: self.save_input("ro0", "float"))
        initial_values_group_layout.addWidget(self.gui_ro0)

        self.gui_u0 = LabelWithInputLine("u init.", "??", event=lambda: self.save_input("u0", "float"))
        initial_values_group_layout.addWidget(self.gui_u0)

        self.gui_v0 = LabelWithInputLine("v init.", "??", event=lambda: self.save_input("v0", "float"))
        initial_values_group_layout.addWidget(self.gui_v0)

        self.gui_p0 = LabelWithInputLine("p init.", "??", event=lambda: self.save_input("p0", "float"))
        initial_values_group_layout.addWidget(self.gui_p0)

        self.initial_values_group_box.setLayout(initial_values_group_layout)
        panelLayout.addWidget(self.initial_values_group_box)



        self.computation_settings_group_box = QGroupBox("Computation settings")
        computation_settings_group_layout = QVBoxLayout()

        self.gui_comp_mode = LabelWithComboBox("Computation mode", ["Interactive", "Batch"], event=[self.set_gui_visibility, lambda: self.save_input("comp_mode")])
        computation_settings_group_layout.addWidget(self.gui_comp_mode)

        self.gui_batch_size = LabelWithInputLine("Batch size", "100", event=lambda: self.save_input("batch_size", "int"))
        computation_settings_group_layout.addWidget(self.gui_batch_size)

        self.gui_stop_condition = LabelWithComboBox("Stop condition", ["Iter", "Time","Residual"], event=lambda: self.save_input("stop_condition"))
        computation_settings_group_layout.addWidget(self.gui_stop_condition)

        self.gui_stop_condition_value = LabelWithInputLine("Stop condition value", "100", event=lambda: self.save_input("stop_condition_value", "float"))
        computation_settings_group_layout.addWidget(self.gui_stop_condition_value)

        self.gui_cfl = LabelWithInputLine("CFL", "0.8", event=lambda: self.save_input("cfl", "float"))
        computation_settings_group_layout.addWidget(self.gui_cfl)

        self.gui_pseudo_time = LabelWithCheckBox("Pseudo-time", False, False, event=[self.set_gui_visibility, lambda: self.save_input("pseudo_time")])
        computation_settings_group_layout.addWidget(self.gui_pseudo_time)

        self.gui_min_dt = LabelWithInputLine("Min dt", "-1", event=lambda: self.save_input("min_dt", "float"))
        computation_settings_group_layout.addWidget(self.gui_min_dt)

        self.gui_max_dt = LabelWithInputLine("Max dt", "-1", event=lambda: self.save_input("max_dt", "float"))
        computation_settings_group_layout.addWidget(self.gui_max_dt)

        self.gui_display = LabelWithCheckBox("Display", False, False, event=[self.set_gui_visibility, lambda: self.save_input("display")])
        computation_settings_group_layout.addWidget(self.gui_display)

        self.gui_display_update_time = LabelWithInputLine("Display update time", "0.00001", event=lambda: self.save_input("display_update_time", "float"))
        computation_settings_group_layout.addWidget(self.gui_display_update_time)

        self.gui_colormap = LabelWithComboBox("Colormap mode", session_parameters_dict["color_maps"].keys(),
                                                   event=lambda: self.save_input("colormap"))
        computation_settings_group_layout.addWidget(self.gui_colormap)
        self.gui_colormap_mode = LabelWithComboBox("Colormap mode", ["Global", "Local", "Manual"],
                                               event=[self.set_gui_visibility, lambda: self.save_input("colormap_mode")])
        computation_settings_group_layout.addWidget(self.gui_colormap_mode)
        self.gui_cm_value_min = LabelWithInputLine("Min value", "0",
                                                 event=lambda: self.save_input("cm_value_min"))
        computation_settings_group_layout.addWidget(self.gui_cm_value_min)
        self.gui_cm_value_max = LabelWithInputLine("Max value", "100",
                                                   event=lambda: self.save_input("cm_value_max"))
        computation_settings_group_layout.addWidget(self.gui_cm_value_max)

        self.gui_image_capture = LabelWithCheckBox("Image capture", False, False, event=[self.set_gui_visibility, lambda: self.save_input("image_capture")])
        computation_settings_group_layout.addWidget(self.gui_image_capture)

        self.gui_image_directory = LabelWithInputLine("Image directory", DEFAULT_IMAGE_DIR, event=lambda: self.save_input("image_directory"))
        computation_settings_group_layout.addWidget(self.gui_image_directory)

        self.gui_fps = LabelWithInputLine("FPS", "10", event=lambda: self.save_input("fps", "int"))
        computation_settings_group_layout.addWidget(self.gui_fps)

        self.computation_settings_group_box.setLayout(computation_settings_group_layout)
        panelLayout.addWidget(self.computation_settings_group_box)

        bottom_buttons_layout=QHBoxLayout()

        self.start_button = QPushButton("Start")
        #self.start_button.clicked.connect(self.collect_computation_parameters)
        self.start_button.clicked.connect(start_computation)
        bottom_buttons_layout.addWidget(self.start_button)

        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(pause_computation)
        bottom_buttons_layout.addWidget(self.pause_button)

        self.stop_button = QPushButton("Stop")
        bottom_buttons_layout.addWidget(self.stop_button)
        self.stop_button.clicked.connect(stop_computation)

        self.save_result_button = QPushButton("Save result")
        self.save_result_button.clicked.connect(self.spawn_save_result_dialog)
        bottom_buttons_layout.addWidget(self.save_result_button)

        self.adapt_mesh_button = QPushButton("adapt mesh")
        bottom_buttons_layout.addWidget(self.adapt_mesh_button)

        panelLayout.addLayout(bottom_buttons_layout)

        self.indicators_layout=QGridLayout()
        self.indicators_layout.setColumnStretch(0, 0)
        self.indicators_layout.setColumnStretch(1, 0)
        self.indicators_layout.setColumnStretch(2, 1)

        self.indicator_text_compute = QLabel("Computing")
        self.indicator_text_compute.setFixedSize(70, 20)
        self.indicator_compute = QLabel("")
        self.indicator_compute.setFixedSize(20, 20)
        self.indicator_compute.setStyleSheet("border-radius: 10px; background-color: red;")
        self.indicators_layout.addWidget(self.indicator_text_compute, 0, 0, alignment=Qt.AlignCenter)
        self.indicators_layout.addWidget(self.indicator_compute,1,0, alignment=Qt.AlignCenter)

        self.indicator_text_image_capture = QLabel("Image Capture")
        self.indicator_text_image_capture.setFixedSize(90, 20)
        self.indicator_image_capture = QLabel("")
        self.indicator_image_capture.setFixedSize(20, 20)
        self.indicator_image_capture.setStyleSheet("border-radius: 10px; background-color: red;")
        self.indicators_layout.addWidget(self.indicator_text_image_capture, 0, 1, alignment=Qt.AlignCenter)
        self.indicators_layout.addWidget(self.indicator_image_capture, 1, 1, alignment=Qt.AlignCenter)

        panelLayout.addLayout(self.indicators_layout)

        self.gui_cur_time = LabelWithInputLine("Time", "0.000000", read_only=True)
        panelLayout.addWidget(self.gui_cur_time)
        self.gui_cur_dt = LabelWithInputLine("dt", "0.000000", read_only=True)
        panelLayout.addWidget(self.gui_cur_dt)
        self.gui_cur_iter = LabelWithInputLine("Iter", "1234", read_only=True)
        panelLayout.addWidget(self.gui_cur_iter)
        self.gui_cur_residual = LabelWithInputLine("Residual", "0.000000", read_only=True)
        panelLayout.addWidget(self.gui_cur_residual)
        self.gui_cur_compute_time = LabelWithInputLine("Compute time", "123.456", read_only=True)
        panelLayout.addWidget(self.gui_cur_compute_time)


        self.group_multi_flow_on = [self.gui_num_of_components, self.gui_dim_values_mc, self.table_gas_prop,
                                    self.table_ro_init]
        self.group_multi_flow_off = [self.gui_dim_values, self.gui_ref_ro, self.gui_ref_p, self.gui_mu,
                                     self.gui_conv_solver, self.gui_entropy_fix,self.gui_low_mach,self.gui_low_mach_m0, self.gui_vl, self.gui_vnl,
                                     self.gui_vacuum_resolver, self.gui_p_tol, self.gui_p_max_iter,
                                     self.gui_viscid_flow, self.gui_g, self.gui_ro0, self.gui_dyn_visc,
                                     self.gui_dyn_bulk_visc, self.gui_thermal_cond, self.gui_calculate_expressions]
        self.group_dim_values_on = [self.gui_ref_ro, self.gui_ref_p, self.gui_mu]
        self.group_roe_on = [self.gui_entropy_fix, self.gui_vl, self.gui_vnl,self.gui_low_mach,self.gui_low_mach_m0]
        self.group_turkel_on = [self.gui_vl, self.gui_vnl,self.gui_low_mach,self.gui_low_mach_m0]
        self.group_exact_godunov_on = [self.gui_vacuum_resolver, self.gui_p_tol, self.gui_p_max_iter]
        self.group_viscid_flow_on = [self.gui_dyn_visc, self.gui_dyn_bulk_visc, self.gui_thermal_cond, self.gui_modified_visc_stress_tensor]
        self.group_load_init_values_on = [self.load_init_values_browse_button, self.gui_line_load_init_values, self.gui_value_interpolation, self.gui_use_previous_result]
        self.group_load_init_values_off = [self.table_ro_init, self.gui_ro0, self.gui_u0, self.gui_v0, self.gui_p0]
        self.group_use_previous_result_off = [self.load_init_values_browse_button, self.gui_line_load_init_values, self.gui_value_interpolation]
        self.group_batch_on = [self.gui_batch_size]
        self.group_pseudo_time_off = [self.gui_min_dt, self.gui_max_dt]
        self.group_display_on = [self.gui_display_update_time, self.gui_image_capture, self.gui_fps, self.gui_colormap_mode, self.gui_colormap]
        self.group_colormap_manual_on = [self.gui_cm_value_min, self.gui_cm_value_max]
        self.group_image_capture_on = [self.gui_fps, self.gui_image_directory]
        self.group_calculate_expressions_on = [self.expressions_group_box]

        self.main_panel.setLayout(panelLayout)

    def spawn_save_result_dialog(self):
        if len(session_parameters_dict["computation_result"])>0 and session_parameters_dict["stop_computation"]:
            dialog = SaveResultDialog(self)
            dialog.exec_()
    def spawn_import_result_dialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        file_path, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                   "Result Files (*.res);;All Files (*)", options=options)
        if file_path:
            import_result(file_path)
            self.gui_line_load_init_values.set_text(file_path)
            saveable_parameters_dict["init_values_file"] = file_path

    def enforce_parameter_consistency(self):
        global saveable_parameters_dict
        num_of_components=int(saveable_parameters_dict["num_of_components"])
        for key in ("g","mu","ro0"):
            if len(saveable_parameters_dict[key])<num_of_components:
                saveable_parameters_dict[key].extend([saveable_parameters_dict[key][-1]]*(num_of_components-len(saveable_parameters_dict[key])))
            elif len(saveable_parameters_dict[key])>num_of_components:
                saveable_parameters_dict[key]=saveable_parameters_dict[key][:num_of_components]
        table_cols=len(saveable_parameters_dict["boundary_types_table"][0])
        table_rows = len(saveable_parameters_dict["boundary_types_table"])
        if table_cols>num_of_components+4:
            for i in range(table_rows):
                saveable_parameters_dict["boundary_types_table"][i]=(saveable_parameters_dict["boundary_types_table"][i][:num_of_components+1]+
                                                              saveable_parameters_dict["boundary_types_table"][i][-3:])
        elif table_cols<num_of_components+4:
            for i in range(table_rows):
                saveable_parameters_dict["boundary_types_table"][i]=saveable_parameters_dict["boundary_types_table"][i][:-3] + [0] * (num_of_components + 4 - table_cols) + saveable_parameters_dict["boundary_types_table"][i][-3:]
        #print(num_of_components, saveable_parameters_dict["boundary_types_table"])
    def save_input(self, key, typ=None):
        #print("save input", key)
        global saveable_parameters_dict
        if key in ("g", "mu", "ro0"):
            #print("Special case", self.sender().text(), key)
            saveable_parameters_dict[key] = [self.sender().text()]
        elif key=="multicomponent_flow":
            state=bool(self.sender().checkState())
            saveable_parameters_dict[key] = state
            if not state:
                saveable_parameters_dict["num_of_components"] = "1"
            else:
                saveable_parameters_dict["num_of_components"]=str(max(1,int(saveable_parameters_dict["num_of_components"])))
        elif key == "num_of_components":
            if self.sender().text().isdigit():
                saveable_parameters_dict[key] = str(max(1, int(self.sender().text())))
            else:
                saveable_parameters_dict[key]="2"

        elif key=="table_cond_assignment":
            saveable_parameters_dict["boundary_names"] = self.read_table_col_data(self.table_cond_assignment, 0)
            saveable_parameters_dict["boundaries_table"] = self.read_table_col_data(self.table_cond_assignment, 1)
        elif key=="table_bound_cond":
            saveable_parameters_dict["boundary_types_table"] = self.read_table_data(self.table_bound_cond)
        elif key == "table_expressions":
            saveable_parameters_dict["expression_table"] = self.read_table_data(self.table_expressions)
            #session_parameters_dict["expr_result"]["table"]=copy.deepcopy(saveable_parameters_dict["expression_table"])
            if not(session_parameters_dict["stop_computation"]):
                make_all_expr_table()
        elif key=="table_gas_prop":
            saveable_parameters_dict["mu"] = self.read_table_col_data(self.table_gas_prop, 1)
            saveable_parameters_dict["g"] = self.read_table_col_data(self.table_gas_prop, 0)
        elif key=="table_ro_init":
            saveable_parameters_dict["ro0"] = self.read_table_col_data(self.table_ro_init, 0)
        elif key=="table_post_expressions":
            saveable_parameters_dict[key]=self.read_table_data(self.table_post_expressions)
            if not (session_parameters_dict["stop_computation"]):
                make_all_expr_table()
        elif key=="table_pre_expressions":
            saveable_parameters_dict[key] = self.read_table_data(self.table_pre_expressions)
            if not (session_parameters_dict["stop_computation"]):
                make_all_expr_table()

        else:
            if isinstance(self.sender(), QLineEdit):
                saveable_parameters_dict[key]= self.sender().text()
                # if typ=="float":
                #     saveable_parameters_dict[key]=float(saveable_parameters_dict[key])
                # elif typ=="int":
                #     saveable_parameters_dict[key] = int(saveable_parameters_dict[key])
            elif isinstance(self.sender(), QComboBox):
                saveable_parameters_dict[key] = self.sender().currentText()
            elif isinstance(self.sender(), QCheckBox):
                saveable_parameters_dict[key] = bool(self.sender().checkState())
            else:
                print("trying to save an unknown type", self.sender(), key)


    def set_computation_parameters_gui(self):
        global saveable_parameters_dict
        self.gui_line_mesh_file.set_text(saveable_parameters_dict["mesh"])
        self.gui_stop_condition.set_text(saveable_parameters_dict["stop_condition"])
        self.gui_stop_condition_value.set_text(saveable_parameters_dict["stop_condition_value"])
        self.gui_cfl.set_text(saveable_parameters_dict["cfl"])
        self.gui_pseudo_time.set_state(saveable_parameters_dict["pseudo_time"])
        self.gui_min_dt.set_text(saveable_parameters_dict["min_dt"])
        self.gui_max_dt.set_text(saveable_parameters_dict["max_dt"])
        self.gui_display.set_state(saveable_parameters_dict["display"])
        if not(saveable_parameters_dict["colormap"] in session_parameters_dict["color_maps"]):
            saveable_parameters_dict["colormap"]="default"
        self.gui_colormap.set_text(saveable_parameters_dict["colormap"])
        self.gui_colormap_mode.set_text(saveable_parameters_dict["colormap_mode"])
        self.gui_cm_value_min.set_text(saveable_parameters_dict["cm_value_min"])
        self.gui_cm_value_max.set_text(saveable_parameters_dict["cm_value_max"])
        self.gui_display_update_time.set_text(saveable_parameters_dict["display_update_time"])
        self.gui_image_capture.set_state(saveable_parameters_dict["image_capture"])
        self.gui_thermal_cond.set_text(saveable_parameters_dict["therm_cond"])
        self.gui_u0.set_text(saveable_parameters_dict["u0"])
        self.gui_v0.set_text(saveable_parameters_dict["v0"])
        self.gui_p0.set_text(saveable_parameters_dict["p0"])
        self.gui_dim_values.set_state(saveable_parameters_dict["dim_values"])
        self.gui_ref_ro.set_text(saveable_parameters_dict["ref_ro"])
        self.gui_ref_p.set_text(saveable_parameters_dict["ref_p"])
        self.gui_multi_flow.set_state(saveable_parameters_dict["multicomponent_flow"])
        self.gui_num_of_components.set_text(saveable_parameters_dict["num_of_components"])
        self.gui_comp_mode.set_text(saveable_parameters_dict["comp_mode"])
        self.gui_batch_size.set_text(saveable_parameters_dict["batch_size"])
        self.gui_viscid_flow.set_state(saveable_parameters_dict["viscid_flow"])
        self.gui_dyn_visc.set_text(saveable_parameters_dict["dyn_visc"])
        self.gui_dyn_bulk_visc.set_text(saveable_parameters_dict["dyn_visc_bulk"])
        self.gui_rk_method.set_text(saveable_parameters_dict["rk_method"])
        self.gui_conv_solver.set_text(saveable_parameters_dict["conv_solver"])
        self.gui_entropy_fix.set_text(saveable_parameters_dict["entropy_fix"])
        self.gui_vl.set_text(saveable_parameters_dict["turkel_vl"])
        self.gui_vnl.set_text(saveable_parameters_dict["turkel_vnl"])
        self.gui_p_tol.set_text(saveable_parameters_dict["godunov_p_tol"])
        self.gui_p_max_iter.set_text(saveable_parameters_dict["godunov_p_iter"])
        self.gui_vacuum_resolver.set_state(saveable_parameters_dict["vacuum_resolver"])
        self.gui_fps.set_text(saveable_parameters_dict["fps"])
        self.gui_image_directory.set_text(saveable_parameters_dict["image_directory"])
        self.gui_load_init_values.set_state(saveable_parameters_dict["load_init_values"])
        self.gui_line_load_init_values.set_text(saveable_parameters_dict["init_values_file"])
        self.gui_value_interpolation.set_state(saveable_parameters_dict["value_interpolation"])
        self.gui_modified_visc_stress_tensor.set_state(saveable_parameters_dict["modified_visc_stress_tensor"])
        self.gui_calculate_expressions.set_state(saveable_parameters_dict["calculate_expressions"])
        self.gui_low_mach.set_state(saveable_parameters_dict["low_mach"])
        self.gui_low_mach_m0.set_text(saveable_parameters_dict["low_mach_m0"])


        self.table_cond_assignment.setRowCount(len(saveable_parameters_dict["boundaries_table"]))
        self.set_table_col_data(self.table_cond_assignment, 0, saveable_parameters_dict["boundary_names"])

        self.table_bound_cond.setRowCount(len(saveable_parameters_dict["boundary_types_table"]))
        table_col=len(saveable_parameters_dict["boundary_types_table"][0])
        self.table_bound_cond.setColumnCount(table_col)
        if table_col==5:
            self.table_bound_cond.setHorizontalHeaderLabels(["Type", "ro", "u", "v", "p"])
        else:
            self.table_bound_cond.setHorizontalHeaderLabels(["Type"]+["ro"+str(i) for i in range(table_col-4)] +["u", "v", "p"])
        self.set_table_data(self.table_bound_cond, saveable_parameters_dict["boundary_types_table"])

        self.set_table_col_data(self.table_cond_assignment, 1, saveable_parameters_dict["boundaries_table"])

        self.table_expressions.setRowCount(len(saveable_parameters_dict["expression_table"]))
        self.set_table_data(self.table_expressions, saveable_parameters_dict["expression_table"])

        self.table_pre_expressions.setRowCount(len(saveable_parameters_dict["table_pre_expressions"]))
        self.set_table_data(self.table_pre_expressions, saveable_parameters_dict["table_pre_expressions"])
        #print(saveable_parameters_dict["table_pre_expressions"])

        self.table_post_expressions.setRowCount(len(saveable_parameters_dict["table_post_expressions"]))
        self.set_table_data(self.table_post_expressions, saveable_parameters_dict["table_post_expressions"])


        self.table_ro_init.setRowCount(len(saveable_parameters_dict["ro0"]))
        self.set_table_col_data(self.table_ro_init, 0, saveable_parameters_dict["ro0"])

        self.table_gas_prop.setRowCount(len(saveable_parameters_dict["mu"]))
        self.set_table_col_data(self.table_gas_prop, 1, saveable_parameters_dict["mu"])
        self.set_table_col_data(self.table_gas_prop, 0, saveable_parameters_dict["g"])

        self.gui_ro0.set_text(saveable_parameters_dict["ro0"][0])
        self.gui_mu.set_text(saveable_parameters_dict["mu"][0])
        self.gui_g.set_text(saveable_parameters_dict["g"][0])



    def set_group_visibility(self, group, state):
        for element in group:
            element.setVisible(state)
    def set_gui_visibility(self):
        if self.gui_multi_flow.get_state():
            self.set_group_visibility(self.group_multi_flow_on, True)
            self.set_group_visibility(self.group_multi_flow_off, False)

            self.set_group_visibility(self.group_calculate_expressions_on, False)
        else:
            self.set_group_visibility(self.group_multi_flow_on, False)
            self.set_group_visibility(self.group_multi_flow_off, True)
            if self.gui_calculate_expressions.get_state():
                self.set_group_visibility(self.group_calculate_expressions_on, True)
            else:
                self.set_group_visibility(self.group_calculate_expressions_on, False)
            if self.gui_dim_values.get_state():
                self.set_group_visibility(self.group_dim_values_on, True)
            else:
                self.set_group_visibility(self.group_dim_values_on, False)
            if self.gui_conv_solver.get_text()=="Roe":
                self.set_group_visibility(self.group_roe_on, True)
                self.set_group_visibility(self.group_exact_godunov_on, False)
                if self.gui_entropy_fix.get_text()=="Turkel":
                    self.set_group_visibility(self.group_turkel_on, True)
                else:
                    self.set_group_visibility(self.group_turkel_on, False)
            elif self.gui_conv_solver.get_text()=="Exact Godunov":
                self.set_group_visibility(self.group_roe_on, False)
                self.set_group_visibility(self.group_exact_godunov_on, True)
            if self.gui_viscid_flow.get_state():
                self.set_group_visibility(self.group_viscid_flow_on, True)
            else:
                self.set_group_visibility(self.group_viscid_flow_on, False)
        if self.gui_load_init_values.get_state():
            self.set_group_visibility(self.group_load_init_values_on, True)
            self.set_group_visibility(self.group_load_init_values_off, False)
            if self.gui_use_previous_result.get_state():
                self.set_group_visibility(self.group_use_previous_result_off, False)
            else:
                self.set_group_visibility(self.group_use_previous_result_off, True)
        else:
            self.set_group_visibility(self.group_load_init_values_on, False)
            self.set_group_visibility(self.group_load_init_values_off, True)
            if self.gui_multi_flow.get_state():
                self.gui_ro0.setVisible(False)
                self.table_ro_init.setVisible(True)
            else:
                self.gui_ro0.setVisible(True)
                self.table_ro_init.setVisible(False)
        if self.gui_comp_mode.get_text()=="Batch":
            self.set_group_visibility(self.group_batch_on, True)
        else:
            self.set_group_visibility(self.group_batch_on, False)
        if self.gui_pseudo_time.get_state():
            self.set_group_visibility(self.group_pseudo_time_off, False)
        else:
            self.set_group_visibility(self.group_pseudo_time_off, True)
        if self.gui_display.get_state():
            self.set_group_visibility(self.group_display_on, True)
            if self.gui_colormap_mode.get_text()=="Manual":
                self.set_group_visibility(self.group_colormap_manual_on, True)
            else:
                self.set_group_visibility(self.group_colormap_manual_on, False)
            if self.gui_image_capture.get_state():
                self.set_group_visibility(self.group_image_capture_on, True)
            else:
                self.set_group_visibility(self.group_image_capture_on, False)
        else:
            self.set_group_visibility(self.group_display_on, False)


    def read_table_data(self, tableWidget):
        rows = tableWidget.rowCount()
        cols = tableWidget.columnCount()
        data = []
        for row in range(rows):
            row_data = []
            for col in range(cols):
                item = tableWidget.item(row, col)
                if item is not None:
                    row_data.append(item.text())
                else:
                    row_data.append("")
            data.append(row_data)
        return data

    def read_table_row_data(self, tableWidget, row_index):
        columns = tableWidget.columnCount()
        data = []
        for col in range(columns):
            item = tableWidget.item(row_index, col)
            if item is not None:
                data.append(item.text())
            else:
                data.append("")
        return data

    def read_table_col_data(self, tableWidget, col_index):
        rows = tableWidget.rowCount()
        data = []
        for row in range(rows):
            item = tableWidget.item(row, col_index)
            if item is not None:
                data.append(item.text())
            else:
                data.append("")
        return data

    def set_table_row_data(self, tableWidget, row_index, row):
        for i in range(len(row)):
            tableWidget.setItem(row_index, i, QTableWidgetItem(str(row[i])))
    def set_table_col_data(self, tableWidget, col_index, col):
        for i in range(len(col)):
            tableWidget.setItem(i, col_index, QTableWidgetItem(str(col[i])))
    def set_table_data(self, tableWidget, data):
        for row in range(len(data)):
            for col in range(len(data[0])):
                tableWidget.setItem(row, col, QTableWidgetItem(str(data[row][col])))



class GUIEmitter(QObject):
    data_generated = pyqtSignal([str,str,str,str,str])

class UpdateEmitter(QObject):
    data_changed = pyqtSignal(str)

def make_all_expr_table():
    global saveable_parameters_dict, session_parameters_dict
    expression_table = copy.deepcopy(saveable_parameters_dict["expression_table"])
    for i in range(len(expression_table)):
        expression_table[i].append("line_integral")
    table_pre_expressions = copy.deepcopy(saveable_parameters_dict["table_pre_expressions"])
    for i in range(len(table_pre_expressions)):
        table_pre_expressions[i]=table_pre_expressions[i][:1]+["","",""]+table_pre_expressions[i][1:]+["pre"]
    table_post_expressions = copy.deepcopy(saveable_parameters_dict["table_post_expressions"])
    for i in range(len(table_post_expressions)):
        table_post_expressions[i]=table_post_expressions[i][:1]+["","",""]+table_post_expressions[i][1:]+["post"]

    session_parameters_dict["expr_result"]["table"]=table_pre_expressions+expression_table+table_post_expressions

class CustomTableWidget(QTableWidget):
    customItemChanged = pyqtSignal(QTableWidgetItem)
    customRowsInserted = pyqtSignal(int, int)
    customRowsRemoved = pyqtSignal(int, int)
    def __init__(self, row=0, col=0, num_col=True, mutable=True, fixed_rows=False, event=None ,min_rows=0,editor=True, parent=None):
        # print(parent,row,col)
        super(CustomTableWidget, self).__init__(row, col, parent)
        self.min_rows=min_rows
        self.mutable=mutable
        self.fixed_rows=fixed_rows
        self.num_col=num_col
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setDragDropOverwriteMode(False)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.openTableContextMenu)
        self.renumerate()
        self.is_user_changed=False
        self.itemChanged.connect(self.itemChangedCustom)
        self.model().rowsInserted.connect(self.rowsInsertedCustom)
        self.model().rowsRemoved.connect(self.rowsRemovedCustom)
        self.event=event
        if self.event:
            if isinstance(self.event, list):
                for e in self.event:
                    self.customItemChanged.connect(e)
                    self.customRowsInserted.connect(e)
                    self.customRowsRemoved.connect(e)
            else:
                self.customItemChanged.connect(self.event)
                self.customRowsInserted.connect(self.event)
                self.customRowsRemoved.connect(self.event)
        self.update_row_headers()
        self.model().rowsInserted.connect(self.update_row_headers)
        self.model().rowsRemoved.connect(self.update_row_headers)

        if editor:
            self.horizontalHeader().setSectionsClickable(True)
            self.horizontalHeader().sectionDoubleClicked.connect(self.open_table_editor)

    def update_row_headers(self):
        for row in range(self.rowCount()):
            self.setVerticalHeaderItem(row, QTableWidgetItem(str(row)))
    def itemChangedCustom(self, item):
        if self.is_user_changed:
            #print("user changed text",item.text())
            self.customItemChanged.emit(item)
            self.is_user_changed = False
    def rowsInsertedCustom(self, parent, first, last):
        if self.is_user_changed:
            #print("user inserted row", first, last)
            self.customRowsInserted.emit(first, last)
            self.is_user_changed=False
    def rowsRemovedCustom(self, parent, first, last):
        if self.is_user_changed:
            #print("user removed row", first, last)
            self.customRowsRemoved.emit(first, last)
            self.is_user_changed = False
    def setItem(self, row, column, item):
        #print("is_user_changed=False", row, column, item)
        self.is_user_changed = False
        super().setItem(row, column, item)

    def edit(self, index, trigger, event):
        self.is_user_changed = True
        #print("is_user_changed=True", index, trigger, event)
        return super().edit(index, trigger, event)
    def renumerate(self):
        if self.num_col:
            for i in range(self.rowCount()):
                self.setItem(i, 0, QTableWidgetItem(str(i+1)))
                item = self.item(i, 0)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    def openTableContextMenu(self, position):
        if not self.fixed_rows:
            menu = QMenu()
            menu.addAction("Delete row", self.removeSelectedRows)
            menu.addAction("Add row", self.addRow)
            menu.exec_(self.viewport().mapToGlobal(position))

    def addRow(self):
        self.is_user_changed=True
        #print("is_user_changed=True", "addRow")
        if len(self.selectionModel().selectedRows())>0:
            selected_row = max(self.selectionModel().selectedRows()).row()
            self.insertRow(selected_row+1)
        else:
            self.insertRow(0)
        self.renumerate()
        self.is_user_changed = False
        #print("is_user_changed=False", "addRow")

    def removeSelectedRows(self):
        selected_rows = self.selectionModel().selectedRows()
        if self.min_rows<=self.rowCount()-len(selected_rows):
            self.is_user_changed = True
            #print("is_user_changed=True", "removeSelectedRows")
            for index in sorted(selected_rows, reverse=True):
                self.removeRow(index.row())
            self.renumerate()
            self.is_user_changed = False
            #print("is_user_changed=False", "removeSelectedRows")

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist") and self.mutable:
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist") and self.mutable:
            event.setDropAction(Qt.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasFormat("application/x-qabstractitemmodeldatalist") and self.mutable:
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
            self.renumerate()
        else:
            event.ignore()

    def open_table_editor(self):
        dialog = TableEditor(self)
        dialog.exec_()

class TableEditor(QDialog):
    def __init__(self, parent_table):
        super().__init__()
        self.parent_table = parent_table
        self.setWindowTitle("Edit Table")

        self.table = CustomTableWidget(parent_table.rowCount(), parent_table.columnCount(), parent_table.num_col,
                                       parent_table.mutable, parent_table.fixed_rows, event=None,
                                       min_rows=parent_table.min_rows,editor=False, parent=None)

        for row in range(self.table.rowCount()):
            for col in range(self.table.columnCount()):
                parent_item = parent_table.item(row, col)
                if parent_item:
                    self.table.setItem(row, col, QTableWidgetItem(parent_item.text()))
        headers = [parent_table.horizontalHeaderItem(col).text() if parent_table.horizontalHeaderItem(col) is not None
                   else f"Column {col + 1}" for col in range(parent_table.columnCount())]
        self.table.setHorizontalHeaderLabels(headers)

        layout = QVBoxLayout()
        copy_button = QPushButton("Copy to Clipboard")
        copy_button.clicked.connect(self.copy_table_to_clipboard)
        layout.addWidget(copy_button)
        layout.addWidget(self.table)
        self.setLayout(layout)
        self.table.itemChanged.connect(self.change_parent_item)
        self.table.model().rowsInserted.connect(self.insert_parent_rows)
        self.table.model().rowsRemoved.connect(self.remove_parent_rows)
        if self.parent_table.event:
            if isinstance(self.parent_table.event, list):
                for e in self.parent_table.event:
                    self.table.itemChanged.connect(e)
                    self.table.model().rowsInserted.connect(e)
                    self.table.model().rowsRemoved.connect(e)
            else:
                self.table.itemChanged.connect(self.parent_table.event)
                self.table.model().rowsInserted.connect(self.parent_table.event)
                self.table.model().rowsRemoved.connect(self.parent_table.event)

    def change_parent_item(self, item):
        self.parent_table.setItem(item.row(), item.column(), QTableWidgetItem(item.text()))
    def insert_parent_rows(self, parent, first, last):
        self.parent_table.insertRow(last)
        self.parent_table.renumerate()
    def remove_parent_rows(self, parent, first, last):
        for index in range(first,last+1):
            self.parent_table.removeRow(index)
        self.parent_table.renumerate()
    def copy_table_to_clipboard(self):
        clipboard = QApplication.clipboard()
        rows = []
        for row in range(self.table.rowCount()):
            row_data = []
            for col in range(self.table.columnCount()):
                cell_item = self.table.item(row, col)
                if cell_item:
                    row_data.append(cell_item.text())
                else:
                    row_data.append("")
            rows.append("\t".join(row_data))
        clipboard.setText("\n".join(rows))

class LabelWithInputLine(QWidget):
    def __init__(self, label_text, line_init_text, event=None, read_only=False, parent=None):
        super().__init__(parent)

        self.label = QLabel(label_text)
        self.line = QLineEdit(line_init_text)
        if read_only:
            self.line.setReadOnly(True)
        if event:
            if isinstance(event, list):
                for e in event:
                    self.line.textEdited.connect(e)
            else:
                self.line.textEdited.connect(event)
        layout = QHBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.line)
        layout.setContentsMargins(0, 0, 0, 0)

        self.setLayout(layout)

    def get_text(self):
        return self.line.text()

    def get_label_text(self):
        return self.label.text()

    def set_text(self,text):
        self.line.setText(str(text))

    def set_label_text(self,text):
        self.label.setText(str(text))



class LabelWithCheckBox(QWidget):
    def __init__(self, label_text, cbox_init_state=False ,fixed=False, event=None, parent=None):
        super().__init__(parent)

        self.label = QLabel(label_text)
        self.cbox = QCheckBox(text="")
        if cbox_init_state>0:
            cbox_init_state=2
        self.cbox.setCheckState(cbox_init_state)
        self.cbox.setTristate(False)
        if fixed:
            self.cbox.setEnabled(False)

        if event:
            if isinstance(event, list):
                for e in event:
                    self.cbox.toggled.connect(e)
            else:
                self.cbox.toggled.connect(event)
        layout = QHBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.cbox)
        layout.setContentsMargins(0, 0, 0, 0)

        self.setLayout(layout)

    def get_state(self):
        return self.cbox.checkState()

    def get_label_text(self):
        return self.label.text()

    def set_state(self,state):
        if bool(state):
            state=2
        self.cbox.setCheckState(state)

    def set_label_text(self,text):
        self.label.setText(str(text))

class LabelWithComboBox(QWidget):
    def __init__(self, label_text, combo_box_content, event=None, parent=None):
        super().__init__(parent)

        self.label = QLabel(label_text)
        self.combo_box = QComboBox()
        self.combo_box.addItems(combo_box_content)
        if event:
            if isinstance(event, list):
                for e in event:
                    self.combo_box.activated.connect(e)
            else:
                self.combo_box.activated.connect(event)

        layout = QHBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.combo_box)
        layout.setContentsMargins(0, 0, 0, 0)

        self.setLayout(layout)

    def get_text(self):
        return self.combo_box.currentText()

    def get_label_text(self):
        return self.label.text()

    def set_text(self,text):
        self.combo_box.setCurrentText(str(text))

    def set_label_text(self,text):
        self.label.setText(str(text))

def start_computation():
    global computation_thread, window
    if session_parameters_dict["stop_computation"] and session_parameters_dict["computation_stopped"] and not session_parameters_dict["image_saving_working"]:
        try:
            if saveable_parameters_dict["multicomponent_flow"]:
                saveable_parameters_dict["calculate_expressions"]=False
                window.set_computation_parameters_gui()
            session_parameters_dict["stop_computation"]=False
            session_parameters_dict["computation_stopped"]=False
            session_parameters_dict["pause_computation"] = False
            if not(saveable_parameters_dict["use_previous_result"] and saveable_parameters_dict["load_init_values"]):
                session_parameters_dict["expr_result"] = {"data":[],"time":[],"iter":[],"table":[[]]}
                make_all_expr_table()
            #computation_thread = threading.Thread(target=Compute.safe_start)
            computation_thread = threading.Thread(target=Compute.start)
            computation_thread.start()
        except Exception as err:
            session_parameters_dict["stop_computation"] = True
            session_parameters_dict["computation_stopped"] = True
            session_parameters_dict["pause_computation"] = False
            print(f"Computation thread terminated with error: {err}")
def stop_computation():
    global computation_thread
    session_parameters_dict["stop_computation"]=True
    session_parameters_dict["pause_computation"]=False
    try:
        computation_thread.join()
    except:
        pass
def pause_computation():
    if not(session_parameters_dict["stop_computation"]):
        session_parameters_dict["pause_computation"] = not(session_parameters_dict["pause_computation"])
    else:
        session_parameters_dict["pause_computation"] = False
def import_config(config_path=DEFAULT_CONFIG_PATH):
    global saveable_parameters_dict, session_parameters_dict
    try:
        with open(config_path, 'r') as json_file:
            conf = json.load(json_file)
            conf["multicomponent_flow"] = bool(conf["multicomponent_flow"])
            conf["image_capture"] = bool(conf["image_capture"])
            conf["display"] = bool(conf["display"])
            conf["pseudo_time"] = bool(conf["pseudo_time"])
            conf["dim_values"] = bool(conf["dim_values"])
        import_mesh(conf["mesh"])
    except Exception as e:
        session_parameters_dict["config_name"] = "built-in_config.cfg"
        print("Error:",e)
        conf = {}
    session_parameters_dict["config_name"] = Path(config_path).name
    saveable_parameters_dict = {"mesh": "None", "boundary_names": ["boundary0"], "boundary_types_table": [[0] * 5], "boundaries_table": [0],
                 "stop_condition": "Time",
                 "stop_condition_value": 0.5, "cfl": 0.8, "pseudo_time": False, "min_dt": -1, "max_dt": -1,
                 "display": True,
                 "display_update_time": 0.1, "image_capture": False, "ro0": [1], "u0": 0, "v0": 0, "p0": 1,
                 "g": [1.4],
                 "dim_values": False, "ref_ro": -1, "ref_p": -1, "mu": [0.02898], "multicomponent_flow": False,
                 "num_of_components": 1, "comp_mode": "Interactive",
                 "batch_size": 1000, "viscid_flow": False, "dyn_visc": 18.3 * 10 ** (-6), "dyn_visc_bulk": 0,
                 "therm_cond": 0.0259, "expression_table": [],
                 "conv_solver": "Roe", "entropy_fix": "Harten-Hyman1", "turkel_vl": 0.1, "turkel_vnl": 0.2,
                "godunov_p_tol": 1e-6, "godunov_p_iter": 25, "low_mach":False,"low_mach_m0":0.05,
                "vacuum_resolver": True, "fps":10, "load_init_values": False, "init_values_file":"", "value_interpolation": False,
                "image_directory": DEFAULT_IMAGE_DIR,"colormap_mode": "Global", "cm_value_max":100,
                "cm_value_min":0, "colormap":"default","modified_visc_stress_tensor":False,
                "calculate_expressions": False, "table_post_expressions":[], "table_pre_expressions":[],"rk_method":"JST-5"}

    if len(conf) > 1:
        print("Loading config:", config_path)
        for k in conf.keys():
            saveable_parameters_dict[k] = conf[k]
        saveable_parameters_dict["multicomponent_flow"] = bool(saveable_parameters_dict["multicomponent_flow"])
        saveable_parameters_dict["dim_values"] = bool(saveable_parameters_dict["dim_values"])
        saveable_parameters_dict["image_capture"] = bool(saveable_parameters_dict["image_capture"])
        saveable_parameters_dict["pseudo_time"] = bool(saveable_parameters_dict["pseudo_time"])
        saveable_parameters_dict["display"] = bool(saveable_parameters_dict["display"])
    else:
        print("Using built-in default config")
    print(saveable_parameters_dict)
    if not saveable_parameters_dict["multicomponent_flow"]:
        saveable_parameters_dict["num_of_components"] = 1
    else:
        saveable_parameters_dict["num_of_components"] = max(2, int(saveable_parameters_dict["num_of_components"]))
    saveable_parameters_dict["use_previous_result"]=False
def set_initial_computation_parameters():
    global BoundTypes, BTypes, BTypes_inv, saveable_parameters_dict, session_parameters_dict
    BoundTypes = ("Wall", "Opening", "Only in", "Only out", "Supersonic out", "Supersonic in")
    BTypes = {"Wall": 0, "Opening": 1, "Only in": 2, "Only out": 3, "Supersonic out": 4, "Supersonic in": 5}
    BTypes_inv = {0: "Wall", 1: "Opening", 2: "Only in", 3: "Only out", 4: "Supersonic out", 5: "Supersonic in"}
    import_config()

def enforce_mesh_gui_consistency():
    saveable_parameters_dict["boundary_names"]=session_parameters_dict["mesh"]["boundary_names"]
    len_bound_table=len(saveable_parameters_dict["boundaries_table"])
    bounds_num=len(session_parameters_dict["mesh"]["boundary_names"])
    if len_bound_table>bounds_num:
        saveable_parameters_dict["boundaries_table"]=saveable_parameters_dict["boundaries_table"][:bounds_num]
    elif len_bound_table<bounds_num:
        saveable_parameters_dict["boundaries_table"].extend([0]*(bounds_num-len_bound_table))

def import_mesh(file):
    global session_parameters_dict
    ts = time.time()
    with open(file, 'r') as json_file:
        imported_mesh = orjson.loads(json_file.read())
        # imported_mesh = json.load(json_file)
    print("Mesh opened",ts - time.time())
    session_parameters_dict["mesh"] = {}
    if "Nodes" in imported_mesh.keys():
        if not("MixedMesh" in imported_mesh.keys()):
            session_parameters_dict["mesh"]["is_mixed_mesh"]=False
        else:
            session_parameters_dict["mesh"]["is_mixed_mesh"]=imported_mesh["MixedMesh"]
        if session_parameters_dict["mesh"]["is_mixed_mesh"]:
            session_parameters_dict["mesh"]["nface_of_cell"] = np.array(imported_mesh["nface_of_cell"], np.int32)

        session_parameters_dict["mesh"]["nodes"] = np.array(imported_mesh["Nodes"], dtype=np.float32)
        session_parameters_dict["mesh"]["cells"] = np.array(imported_mesh["Cells"], dtype=np.int32)
        print("number of cells:",len(session_parameters_dict["mesh"]["cells"]))
        session_parameters_dict["mesh"]["cell_centres"] = np.array(imported_mesh["CellCentre"], dtype=np.float32)
        session_parameters_dict["mesh"]["faces"] = np.array(imported_mesh["Faces"], dtype=np.int32)
        session_parameters_dict["mesh"]["neighbour_cells"] = np.array(imported_mesh["NeighbourCells"], dtype=np.int32)
        session_parameters_dict["mesh"]["normals_signs"] = np.array(imported_mesh["Normals_sign"], dtype=np.float32)
        session_parameters_dict["mesh"]["normals"] = np.array(imported_mesh["Normals"], dtype=np.float32)
        session_parameters_dict["mesh"]["cell_areas"] = np.array(imported_mesh["Cells_Volumes"], dtype=np.float32)
        session_parameters_dict["mesh"]["face_from_cell"] = np.array(imported_mesh["face_from_cell"], dtype=np.int32)
        session_parameters_dict["mesh"]["cell_from_face"] = np.array(imported_mesh["cell_from_face"], dtype=np.int32)
        session_parameters_dict["mesh"]["face_lengths"] = np.array(imported_mesh["Faces_Areas"], dtype=np.float32)
        session_parameters_dict["mesh"]["boundary_face_from_face"] = np.array(imported_mesh["BFace_from_face"], dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_cell_from_cell"] = np.array(imported_mesh["BCell_from_cell"], dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_faces"] = np.array(imported_mesh["BoundFaces"], dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_faces_groups"] = imported_mesh["BoundFacesGroups"]
        session_parameters_dict["mesh"]["cavity_points"] = imported_mesh["CavityP"]
        try:
            session_parameters_dict["mesh"]["boundary_names"] = imported_mesh["B_Names"]
        except:
            session_parameters_dict["mesh"]["boundary_names"] =["boundary" + str(i) for i in range(len(imported_mesh["BoundFacesGroups"]))]
    else:
        session_parameters_dict["mesh"]["is_mixed_mesh"] = imported_mesh["is_mixed_mesh"]
        if session_parameters_dict["mesh"]["is_mixed_mesh"]:
            session_parameters_dict["mesh"]["nface_of_cell"] = np.array(imported_mesh["nface_of_cell"], np.int32)

        session_parameters_dict["mesh"]["nodes"] = np.array(imported_mesh["nodes"], dtype=np.float32)
        session_parameters_dict["mesh"]["cells"] = np.array(imported_mesh["cells"], dtype=np.int32)
        print("number of cells:", len(session_parameters_dict["mesh"]["cells"]))
        session_parameters_dict["mesh"]["cell_centres"] = np.array(imported_mesh["CellCentre"], dtype=np.float32)
        session_parameters_dict["mesh"]["faces"] = np.array(imported_mesh["faces"], dtype=np.int32)
        session_parameters_dict["mesh"]["neighbour_cells"] = np.array(imported_mesh["NeighbourCells"], dtype=np.int32)
        session_parameters_dict["mesh"]["normals_signs"] = np.array(imported_mesh["normals_signs"], dtype=np.float32)
        session_parameters_dict["mesh"]["normals"] = np.array(imported_mesh["normals"], dtype=np.float32)
        session_parameters_dict["mesh"]["cell_areas"] = np.array(imported_mesh["Cells_Volumes"], dtype=np.float32)
        session_parameters_dict["mesh"]["face_from_cell"] = np.array(imported_mesh["face_from_cell"], dtype=np.int32)
        session_parameters_dict["mesh"]["cell_from_face"] = np.array(imported_mesh["cell_from_face"], dtype=np.int32)
        session_parameters_dict["mesh"]["face_lengths"] = np.array(imported_mesh["Faces_Areas"], dtype=np.float32)
        session_parameters_dict["mesh"]["boundary_face_from_face"] = np.array(imported_mesh["boundary_face_from_face"],
                                                                              dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_cell_from_cell"] = np.array(imported_mesh["boundary_cell_from_cell"],
                                                                              dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_faces"] = np.array(imported_mesh["boundary_faces"], dtype=np.int32)
        session_parameters_dict["mesh"]["boundary_faces_groups"] = imported_mesh["boundary_faces_groups"]
        session_parameters_dict["mesh"]["cavity_points"] = imported_mesh["cavity_points"]
        try:
            session_parameters_dict["mesh"]["boundary_names"] = imported_mesh["boundary_names"]
        except:
            session_parameters_dict["mesh"]["boundary_names"] = ["boundary" + str(i) for i in
                                                                 range(len(imported_mesh["boundary_faces_groups"]))]

    print("Mesh imported",ts - time.time())
    session_parameters_dict["mesh"]["cell_height"] = np.array(session_parameters_dict["mesh"]["cell_areas"].copy())
    if session_parameters_dict["mesh"]["is_mixed_mesh"]:
        compute_h_mixed_grid_njit(session_parameters_dict["mesh"]["cell_height"], session_parameters_dict["mesh"]["face_lengths"], session_parameters_dict["mesh"]["face_from_cell"], session_parameters_dict["mesh"]["nface_of_cell"])
    else:
        compute_h_njit(session_parameters_dict["mesh"]["cell_height"], session_parameters_dict["mesh"]["face_lengths"], session_parameters_dict["mesh"]["face_from_cell"])
    print("cell_height computed",ts - time.time())

@numba.njit(parallel=True)
def compute_h_njit(H, face_lengths, face_from_cell):
    for i in numba.prange(len(H)):
        H[i] = H[i] * 2 / np.max(face_lengths[face_from_cell[i]])


@numba.njit(parallel=True)
def compute_h_mixed_grid_njit(H, face_lengths, face_from_cell, nface_of_cell):
    for i in numba.prange(len(H)):
        if nface_of_cell[i] == 3:
            H[i] = H[i] * 2 / np.max(face_lengths[face_from_cell[i][:3]])
        elif nface_of_cell[i] == 4:
            H[i] = H[i] / np.max(face_lengths[face_from_cell[i]])
class SaveConfigDialog(QDialog):
    def __init__(self, parent=None):
        super(SaveConfigDialog, self).__init__(parent)
        self.parent=parent
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Save Config", self)
        layout.addWidget(label)

        btn_selectPath = QPushButton("Select Directory", self)
        btn_selectPath.clicked.connect(self.open_directory_dialog)
        layout.addWidget(btn_selectPath)
        layout.addWidget(QLabel("Directory"))
        self.line_path = QLineEdit("")
        layout.addWidget(self.line_path)

        btn_done = QPushButton("Save", self)
        btn_done.clicked.connect(self.save)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def open_directory_dialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        directory = QFileDialog.getExistingDirectory(self, "Select Saving Directory", options=options)
        if directory:
            self.line_path.setText(directory)
    def save(self):
        config_name=self.parent.config_line.text()
        config_directory=self.line_path.text()
        config_path=config_directory+"/"+config_name
        save_config(config_path)
        self.accept()

class SaveResultDialog(QDialog):
    def __init__(self, parent=None):
        super(SaveResultDialog, self).__init__(parent)
        self.parent=parent
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Save result", self)
        layout.addWidget(label)

        btn_selectPath = QPushButton("Select Directory", self)
        btn_selectPath.clicked.connect(self.open_directory_dialog)
        layout.addWidget(btn_selectPath)
        layout.addWidget(QLabel("Directory"))
        self.line_path = QLineEdit("")
        layout.addWidget(self.line_path)
        layout.addWidget(QLabel("Name"))
        self.line_name = QLineEdit(self.parent.config_line.text().split(".")[0].split("/")[-1])
        layout.addWidget(self.line_name)

        btn_done = QPushButton("Save", self)
        btn_done.clicked.connect(self.save)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def open_directory_dialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        directory = QFileDialog.getExistingDirectory(self, "Select Saving Directory", options=options)
        if directory:
            self.line_path.setText(directory)
    def save(self):
        result_name=self.line_name.text()
        result_directory=self.line_path.text()
        export_result_json(session_parameters_dict["computation_result"], session_parameters_dict["mesh"]["cell_centres"], saveable_parameters_dict, file_path=result_directory, file_name=result_name)
        self.accept()
def save_config(path):
    try:
        print(f"Saving config {path} ...")
        config = copy.deepcopy(saveable_parameters_dict)
        with open(path, 'w') as file:
            json.dump(config, file)
        print("Done")
    except Exception as e:
        print("Failed to save config: ", e)


class OpenConfigDialog(QDialog):
    def __init__(self, parent=None):
        super(OpenConfigDialog, self).__init__(parent)
        self.parent=parent
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowCloseButtonHint & ~Qt.WindowMinimizeButtonHint & ~Qt.WindowMaximizeButtonHint)
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        label = QLabel("Open Config", self)
        layout.addWidget(label)


        self.btn_selectPathProject = QPushButton("Select file", self)
        self.btn_selectPathProject.clicked.connect(self.open_directory_dialog)
        layout.addWidget(self.btn_selectPathProject)
        self.label_path = QLabel("Path")
        layout.addWidget(self.label_path)
        self.line_path = QLineEdit("")
        layout.addWidget(self.line_path)

        btn_done = QPushButton("Open", self)
        btn_done.clicked.connect(self.import_config)
        layout.addWidget(btn_done)

        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        layout.addWidget(btn_cancel)

        self.setLayout(layout)

    def open_directory_dialog(self):
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        file_path, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                  "Config Files (*.cfg);;All Files (*)", options=options)
        if file_path:
            self.line_path.setText(file_path)
    def import_config(self):
        config_path=self.line_path.text()
        config_name=Path(config_path).name
        self.parent.config_line.setText(config_name)
        import_config(config_path)
        enforce_mesh_gui_consistency()
        self.parent.set_computation_parameters_gui()
        self.parent.set_gui_visibility()
        self.accept()


def export_result_json(flow_variables, cell_centres, saveable_parameters_dict, file_path="",file_name="result"):
    result={}
    result["parameters"]=saveable_parameters_dict
    result["cell_centres"]=cell_centres.tolist()
    result["flow_variables"]=flow_variables.tolist()
    with open(f'{file_path}/{file_name}.res', 'w') as file:
        json.dump(result, file)
    print(f"Result {file_name}.res saved to {file_path}")
def open_result(file):
    with open(file, 'r') as json_file:
        result = json.load(json_file)
    result["cell_centres"]=np.array(result["cell_centres"], np.float32)
    result["flow_variables"]=np.array(result["flow_variables"], np.float32)
    return result

def import_result(file_path):
    global session_parameters_dict
    result = open_result(file_path)
    session_parameters_dict["initial_values"] = result["flow_variables"]
    session_parameters_dict["initial_values_cell_centres"] = result["cell_centres"]

def update_on_change_thread_func():
    global session_parameters_dict
    observed_keys=session_parameters_dict["observed_keys"]
    session_parameters_dict_copy = {}
    for key in observed_keys:
        if key=="expr_result":
            session_parameters_dict_copy[key] = len(session_parameters_dict[key]["iter"])
        else:
            session_parameters_dict_copy[key]=session_parameters_dict[key]
    while True:
        time.sleep(0.2)
        for key in observed_keys:
            if key=="expr_result":
                if len(session_parameters_dict[key]["iter"])!=session_parameters_dict_copy[key]:
                    window.UpdateEmitter.data_changed.emit(key)
                    session_parameters_dict_copy[key]=len(session_parameters_dict[key]["iter"])
            elif session_parameters_dict_copy[key]!=session_parameters_dict[key]:
                window.UpdateEmitter.data_changed.emit(key)
                session_parameters_dict_copy[key]=session_parameters_dict[key]

def import_color_maps():
    with open(PROGRAM_DIR/"colormaps.txt", 'r') as json_file:
        color_maps = json.load(json_file)
    return color_maps




if __name__ == '__main__':
    saveable_parameters_dict = {}
    session_parameters_dict = {"buffers_ready_to_load": False, "visual_data_update_ready": False,
                               "visual_await_compute": True, "stop_computation": True, "image_saving_working": False,
                               "computation_stopped": True, "pause_computation": False, "initial_values": [],
                               "computation_result": [],
                               "expr_result": {"data": [], "time": [], "iter": [], "table": [[]]}, "mesh": {},
                               "observed_keys": ["stop_computation", "computation_stopped", "image_saving_working",
                                                 "pause_computation","expr_result"], "color_maps": import_color_maps()}
    set_initial_computation_parameters()

    Visual = ComputeVisualization.visual
    visual_thread = threading.Thread(target=Visual, daemon=True)
    visual_thread.start()


    app = QApplication(sys.argv)
    window = MainWindow()

    update_on_change_thread = threading.Thread(daemon=True, target=update_on_change_thread_func)
    update_on_change_thread.start()

    window.show()
    sys.exit(app.exec_())

