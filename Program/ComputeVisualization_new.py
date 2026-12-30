import threading
from PIL import Image
import queue
import time
import cv2
from cuda import cudart
import copy
import numpy as np
import cupy as cp
import os
import pyrr
import glfw
from pathlib import Path

from OpenGL.GL import *
import OpenGL.GL.shaders
import math

from TextRender import TextRenderer
from cudart_interop import CudaOpenGLMappedArray
import __main__ as ComputeGUI

PROGRAM_DIR = Path(__file__).resolve().parent

VERTEX_SHADER = """
#version 330
in vec2 position;
uniform mat4 modelMatrix;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
void main() {
    gl_Position = projectionMatrix*modelMatrix*viewMatrix*vec4(position,0.0f, 1.0f);
}
"""

GEOMETRY_SHADER = """
#version 330 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

flat out int triangleIndex;

void main() {
    for (int i = 0; i < 3; i++) {
        triangleIndex = gl_PrimitiveIDIn;
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
"""
FRAGMENT_SHADER = """
#version 330 core
uniform samplerBuffer colorTexture;

flat in int triangleIndex;
out vec4 outColor;

void main() {
    vec3 color = texelFetch(colorTexture, triangleIndex).rgb;
    outColor = vec4(color, 1.0);
}
"""

FLOW_FRAGMENT_SHADER = """
#version 330 core
uniform samplerBuffer colorTexture;

flat in int triangleIndex;
out vec4 outColor;

uniform float min;
uniform float max;
uniform int n_colors;
uniform vec3 colors[40];

void main() {
    float val = texelFetch(colorTexture, triangleIndex).r;
    float p = (val - min) / (max - min);
    float float_index = p * float(n_colors - 1);
    int index = int(float_index);
    float diff = float_index - float(index);
    int color_index0 = index < n_colors - 1 ? index : n_colors - 1;
    int color_index1 = index < n_colors - 2 ? index + 1 : n_colors - 1;
    color_index0 = color_index0 < 0 ? 0 : color_index0;
    color_index1 = color_index1 < 0 ? 0 : color_index1;
    vec3 color = (1.0f - diff) * colors[color_index0] + diff * colors[color_index1];
    if (isnan(color.r)) {
        color= vec3(1.0, 0.0, 1.0);
    } 
    
    outColor = vec4(color, 1.0);
}
"""

PRIM_VERTEX_SHADER = """
#version 330
in vec2 position;
uniform vec3 color;
uniform mat4 modelMatrix;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
out vec3 fragColor;
void main() {
    gl_Position = projectionMatrix*modelMatrix*viewMatrix*vec4(position,0.0f, 1.0f);
    fragColor = color;
}
"""
PRIM_FRAGMENT_SHADER = """
#version 330 core
uniform samplerBuffer colorTexture;

in vec3 fragColor;
out vec4 FragColor;

void main() {
    FragColor  = vec4(fragColor, 1.0);
}
"""

def cursor_position_callback(window, xpos, ypos):
    global DragEvent, last_pos_x, last_pos_y, zoomx, zoomy, DataFrames, zoom_scale
    if DragEvent:
        x, y = glfw.get_cursor_pos(window)
        dx = x - last_pos_x
        dy = y - last_pos_y
        F = -1
        for i in range(len(DataFrames)):
            Xmin, Ymin = DataFrames[i][0]
            Xmax, Ymax = DataFrames[i][1]
            if Xmin <= x <= Xmax and Ymin <= y <= Ymax:
                F = i
                break
        if F != -1:
            zoomx -= dx / (DataFrames[F][1][0] - DataFrames[F][0][0]) / zoom_scale
            zoomy += dy / (DataFrames[F][1][1] - DataFrames[F][0][1]) / zoom_scale

            if zoomx + 1 / zoom_scale > 1:
                zoomx = 1 - 1 / zoom_scale
            if zoomy + 1 / zoom_scale > 1:
                zoomy = 1 - 1 / zoom_scale
            if zoomx < 0:
                zoomx = 0
            if zoomy < 0:
                zoomy = 0

        last_pos_x = x
        last_pos_y = y
def scroll_callback(window, xoffset, yoffset):
    global zoom_scale, zoomx, zoomy, DataFrames
    x, y = glfw.get_cursor_pos(window)
    F = -1
    for i in range(len(DataFrames)):
        Xmin, Ymin = DataFrames[i][0]
        Xmax, Ymax = DataFrames[i][1]
        if Xmin <= x <= Xmax and Ymin <= y <= Ymax:
            F = i
            break
    if F != -1:
        DataX = abs((x - DataFrames[F][0][0]) / (DataFrames[F][1][0] - DataFrames[F][0][0])) / zoom_scale + zoomx
        DataY = abs(1 - (y - DataFrames[F][0][1]) / (DataFrames[F][1][1] - DataFrames[F][0][1])) / zoom_scale + zoomy
        dz = 1.1 if yoffset < 0 else 1 / 1.1
        zoomx = DataX + (zoomx - DataX) / dz
        zoomy = DataY + (zoomy - DataY) / dz
        zoom_scale *= dz
        if zoomx + 1 / zoom_scale > 1:
            zoomx = 1 - 1 / zoom_scale
        if zoomy + 1 / zoom_scale > 1:
            zoomy = 1 - 1 / zoom_scale
        if zoomx < 0:
            zoomx = 0
        if zoomy < 0:
            zoomy = 0
        if zoom_scale <= 1.09:
            zoomx, zoomy = 0, 0
            zoom_scale = 1
def mouse_button_callback(window, button, action, mods):
    global menu_visible, menu_x, menu_y, menu_size_x, menu_size_y, DispMode, DragEvent, last_pos_x, last_pos_y, cur_tab, width
    if button == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS:
        menu_x, menu_y = glfw.get_cursor_pos(window)
        menu_visible = not (menu_visible)
    elif button == glfw.MOUSE_BUTTON_LEFT:
        x, y = glfw.get_cursor_pos(window)
        if menu_visible and action == glfw.PRESS:
            if menu_x <= x <= menu_x + menu_size_x and menu_y <= y <= menu_y + menu_size_y:
                if cur_tab=="plots":
                    N = len(Compute.labels)
                    dy = menu_size_y / (N + 1)
                    for i in range(N + 1):
                        yc = menu_y + dy * i
                        if yc <= y <= yc + dy:
                            DispMode = i
                            break
                elif cur_tab=="charts":
                    if len(ComputeGUI.session_parameters_dict["expr_result"]["data"])>0:
                        N = len(ComputeGUI.session_parameters_dict["expr_result"]["data"][0])
                        n=1
                        for i in range(N):
                            if ComputeGUI.session_parameters_dict["expr_result"]["table"][i][5]=="1":
                                n+=1
                        dy = menu_size_y / n
                        yc = menu_y
                        for i in range(N + 1):
                            if i==0 or ComputeGUI.session_parameters_dict["expr_result"]["table"][i-1][5]=="1":
                                if yc <= y <= yc + dy:
                                    DispMode = i
                                    break
                                yc += dy
            menu_visible = False
        else:
            if width-130<x<width-30 and 20<y<50 and action == glfw.PRESS:
                if cur_tab == "plots":
                    cur_tab = "charts"
                elif cur_tab == "charts":
                    cur_tab = "plots"
                DispMode = 0
            else:
                # print("LMB",action)
                if action == glfw.PRESS:
                    # print("PRESS")
                    DragEvent = True
                    last_pos_x, last_pos_y = glfw.get_cursor_pos(window)
                elif action == glfw.RELEASE:
                    # print("RELEASE")
                    DragEvent = False



def setup_buffers(Ntriangles, Nvert):
    ftype = np.float32
    itype = np.uint32

    vertex_bytes = 3 * Nvert * ftype().nbytes
    index_bytes = 3 * Ntriangles * itype().nbytes

    flags = cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard

    VBO = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, VBO)
    glBufferData(GL_ARRAY_BUFFER, vertex_bytes, None, GL_DYNAMIC_DRAW)
    vertex_buffer = CudaOpenGLMappedArray(ftype, (Nvert, 2), VBO, flags)

    EBO = glGenBuffers(1)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_bytes, None, GL_DYNAMIC_DRAW)
    index_buffer = CudaOpenGLMappedArray(itype, (Ntriangles, 3), EBO, flags)

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    return vertex_buffer, index_buffer


def setup_color_buffers(Ntriangles):
    ftype = np.float32

    color_bytes = 1 * Ntriangles * ftype().nbytes

    flags = cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard
    CBO = glGenBuffers(1)
    glBindBuffer(GL_TEXTURE_BUFFER, CBO)
    glBufferData(GL_TEXTURE_BUFFER, color_bytes, None, GL_DYNAMIC_DRAW)
    color_buffer = CudaOpenGLMappedArray(ftype, (Ntriangles, 1), CBO, flags)

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_TEXTURE_BUFFER, 0)

    color_texture = glGenTextures(1)
    vao = glGenVertexArrays(1)
    return color_buffer, color_texture, vao


def update_vertices_and_index(vertex_buffer, vertices, index_buffer, indxs):
    with vertex_buffer as V:
        V[..., 0] = vertices[..., 0]
        V[..., 1] = vertices[..., 1]
    with index_buffer as I:
        I[..., 0] = indxs[..., 0]
        I[..., 1] = indxs[..., 1]
        I[..., 2] = indxs[..., 2]


def update_color(color_buffer, colors):
    with color_buffer as C:
        C[..., 0] = colors


def ortho(left, right, bottom, top, near, far):
    tx = -(right + left) / (right - left)
    ty = -(top + bottom) / (top - bottom)
    tz = -(far + near) / (far - near)
    return np.array([
        [2 / (right - left), 0, 0, 0],
        [0, 2 / (top - bottom), 0, 0],
        [0, 0, -2 / (far - near), 0],
        [tx, ty, tz, 1]
    ], dtype=np.float32)


def translate_and_scale(scaleX, scaleY, x, y, z=0.0):
    return np.array([
        [scaleX, 0, 0, 0],
        [0, scaleY, 0, 0],
        [0, 0, 1, 0],
        [x, y, z, 1]
    ], dtype=np.float32)


def round_to_n(x, n):
    n = int(n) - 1
    x_new = round(x, n - int(math.floor(math.log10(abs(x)))))
    if abs(x_new - int(x_new)) < 0.000000000000001:
        x_new = int(x_new)
    return x_new
def save_images():
    global images_path, save_images_finished, image_queue, frame_rate
    while True:
        filename, data, width, height = image_queue.get()
        if filename is None:
            break
        image = Image.frombytes("RGB", (width, height), data)
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
        image.save(os.path.join(images_path, filename))
    for i in range(len(images_sequence)):
        print(f"Creating video {i+1}/{len(images_sequence)}...")
        if i != 0:
            n = Compute.labels[i - 1].replace("/","-")
        else:
            n = "All"
        create_video(images_path, images_sequence[i], frame_rate, n)
        print(f"Creating video {i + 1}/{len(images_sequence)} ({n}) done.")
    save_images_finished=True
def create_video(image_folder,images, frame_rate,vid_name):
    frame = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, layers = frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')  # 'XVID'
    video = cv2.VideoWriter(os.path.join(image_folder, vid_name+".avi"), fourcc, frame_rate, (width, height))
    for image in images:
        video.write(cv2.imread(os.path.join(image_folder, image)))
    video.release()

def draw_save_images(ort, prim_shader, shader, Uminmax, DataSets, GridDim, N, width, height,
                     Time, dt_real, axis_vao, bulk_text_shader, bulk_text_renderer):
    global images_sequence, Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots
    for i in range(len(Compute.labels) + 1):
        glClearColor(0.9, 0.9, 0.9, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glViewport(0, 0, width, height)
        draw_time(Time, dt_real, width * 0.9, 100, 1 / 2600 * width)
        draw_all_data_plots(ort, prim_shader, shader, Uminmax, DataSets, i, GridDim, N, width,
                            height, axis_vao)
        glUseProgram(bulk_text_shader)
        glUniformMatrix4fv(glGetUniformLocation(bulk_text_shader, "projection"), 1, GL_FALSE, ort)
        bulk_text_renderer.render(Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots)
        capture_image(f"{i}M_{Time}.png", width, height)
        images_sequence[i].append(f"{i}M_{Time}.png")
        Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots = [], [], [], [], []
def capture_image(filename, width=800, height=600):
    global image_queue
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    data = glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE)
    image_queue.put((filename, data, width, height))
def draw_all_data_plots(ort, prim_shader, shader, Uminmax, DataSets, DispMode, GridDim, N, width, height, axis_vao):
    RealXmin = GridDim[0][0]
    RealXmax = GridDim[0][1]
    RealYmin = GridDim[1][0]
    RealYmax = GridDim[1][1]
    RealXsize = RealXmax - RealXmin
    RealYsize = RealYmax - RealYmin
    aspect = RealXsize / RealYsize

    global DataFrames
    DataFrames = []
    if DispMode == 0:
        Xspace = width * 0.9
        Yspace = height * 0.95
        conf = [0, 0, 0]
        for cols in range(1, N + 1):
            rows = np.ceil(N / cols)
            sx = min(Xspace / cols, Yspace / rows * aspect)
            if sx > conf[0]:
                conf = [sx, cols, int(rows)]
        sizex, cols, rows = conf
        sizey = sizex / aspect
        offsetX = sizex / 14
        offsetY = sizey / 14
        sizex = sizex - 4 * offsetX
        sizey = sizey - 4 * offsetY
        # sizey=sizex/aspect

        for i in range(N):
            col = i % cols
            row = (i) // cols + 1
            Xpos = offsetX + col * (sizex + 4 * offsetX)
            Ypos = row * (sizey + 4 * offsetY) - offsetY
            vertex_buffer, index_buffer, color_buffer, color_texture, vao, Ntriangles_, Nvert_, label_, GridDim_, colors_ = \
            DataSets[i]
            Uminmax_ = Uminmax[i]
            DataFrames.append([[Xpos + offsetX, Ypos - offsetY - sizey], [Xpos + offsetX + sizex, Ypos - offsetY]])
            draw_data_plot(sizex, sizey, Xpos, Ypos, offsetX, offsetY, GridDim_, 1, label_, Uminmax_, colors_, ort,
                           prim_shader, 0, 0, 0, shader, vertex_buffer, vao, color_texture,
                           color_buffer, index_buffer, Ntriangles_, axis_vao, width, height)
    else:
        Xspace = width * 0.9
        Yspace = height
        sizex = min(Xspace, Yspace * aspect)
        sizey = sizex / aspect
        offsetX = sizex / 14
        offsetY = sizey / 14
        sizex = sizex - 4 * offsetX
        sizey = sizey - 4 * offsetY

        Xpos = offsetX
        Ypos = sizey + 3 * offsetY
        i = DispMode - 1
        vertex_buffer, index_buffer, color_buffer, color_texture, vao, Ntriangles_, Nvert_, label_, GridDim_, colors_ = \
        DataSets[i]
        Uminmax_ = Uminmax[i]
        DataFrames.append([[Xpos + offsetX, Ypos - offsetY - sizey], [Xpos + offsetX + sizex, Ypos - offsetY]])
        draw_data_plot(sizex, sizey, Xpos, Ypos, offsetX, offsetY, GridDim_, 1, label_, Uminmax_, colors_, ort,
                       prim_shader, 0, 0, 0, shader, vertex_buffer, vao, color_texture,
                       color_buffer, index_buffer, Ntriangles_, axis_vao, width, height)

def draw_data_plot(Xsize, Ysize, posX, posY, offsetX, offsetY, GridDim, txtSize, label, Uminmax, colors, ort, prim_shader,
                   x_rot, y_rot, z_rot, shader, vertex_buffer, vao, color_texture,
                   color_buffer, index_buffer, Ntriangles, axis_vao, w, h):
    draw_axis(Xsize, Ysize, posX, posY, offsetX, offsetY, GridDim, txtSize, label, ort, prim_shader, axis_vao)
    draw_data(Xsize, Ysize, posX + offsetX, posY - offsetY, GridDim, x_rot, y_rot, z_rot, shader, vertex_buffer,
              vao, color_texture, color_buffer, index_buffer, Ntriangles, w, h, Uminmax)
    draw_color_bar(offsetX / 3, Ysize, posX + Xsize + 1.25 * offsetX, posY - offsetY, Uminmax, colors, txtSize, offsetY,
                   ort, prim_shader)


def draw_color_bar(Xsize, Ysize, posX, posY, Uminmax, colors, txtSize, offset, ort, prim_shader):
    glUseProgram(prim_shader)
    trans = translate_and_scale(1, 1, posX, posY, 0.25)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "viewMatrix"), 1, GL_FALSE, np.identity(4, dtype=np.float32))
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "modelMatrix"), 1, GL_FALSE, trans)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "projectionMatrix"), 1, GL_FALSE, ort)
    N = len(colors)
    for i in range(1, N + 1):
        y1 = -Ysize / N * (i - 1)
        y2 = -Ysize / N * i
        vertex_data = np.array([
            0, y1,
            Xsize, y1,
            Xsize, y2,
            0, y1,
            0, y2,
            Xsize, y2], np.float32)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertex_data)
        glEnableVertexAttribArray(glGetAttribLocation(prim_shader, "position"))
        glUniform3fv(glGetUniformLocation(prim_shader, "color"), 1, np.array(colors[i - 1], np.float32))
        glDrawArrays(GL_TRIANGLES, 0, len(vertex_data) // 2)
    glBindVertexArray(0)


    text_size = offset / 2 / 48 * txtSize
    text_symb_w = 26 * text_size
    text_symb_h = text_size * 48
    ys = []

    try:
        for i in range(N + 1):
            ys.append(Uminmax[0] + i / N * (Uminmax[1] - Uminmax[0]))
        MP_y, P_y, y_str = get_nice_numbers(np.array(Uminmax), ys, 3)
        if MP_y > 0:
            MP_y = "+" + str(MP_y)
        elif MP_y == 0:
            MP_y = ""

        for i in range(0, N + 1):
            y = -Ysize / N * i
            add_text(y_str[i], [0, 0, 0], [posX + Xsize * 1.2, posY + y + text_symb_h / 2, 0.5], text_size, 0)

        add_text(f"e{P_y}{MP_y}", [0, 0, 0], [posX - Xsize, posY - Ysize - offset / 2, 0.5], text_size, 0)
    except:
        pass


def draw_data(Xsize, Ysize, posX, posY, GridDim, x_rot, y_rot, z_rot, shader, vertex_buffer, vao, color_texture,
              color_buffer, index_buffer, Ntriangles, w, h, Uminmax):
    global zoom_scale, zoomx, zoomy
    zoom = zoom_scale
    glUseProgram(shader)

    glUniform1f(glGetUniformLocation(shader, "min"), Uminmax[0])
    glUniform1f(glGetUniformLocation(shader, "max"), Uminmax[1])
    glPolygonMode(GL_FRONT, GL_FILL)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer.gl_buffer)
    glEnableVertexAttribArray(glGetAttribLocation(shader, "position"))
    glVertexAttribPointer(glGetAttribLocation(shader, "position"), 2, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))

    glBindTexture(GL_TEXTURE_BUFFER, color_texture)
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32F, color_buffer.gl_buffer)

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer.gl_buffer)

    glActiveTexture(GL_TEXTURE0)
    glBindTexture(GL_TEXTURE_BUFFER, color_texture)

    ort = ortho(0, Xsize, Ysize, 0, -1, 1)
    glUniformMatrix4fv(glGetUniformLocation(shader, "projectionMatrix"), 1, GL_FALSE, ort)

    datax = 0 - GridDim[0][0] / (GridDim[0][1] - GridDim[0][0]) * Xsize * zoom - zoomx * Xsize * zoom
    datay = Ysize + GridDim[1][0] / (GridDim[1][1] - GridDim[1][0]) * Ysize * zoom + zoomy * Ysize * zoom
    datascalex = Xsize / (GridDim[0][1] - GridDim[0][0]) * zoom
    datascaley = -Ysize / (GridDim[1][1] - GridDim[1][0]) * zoom

    trans = translate_and_scale(datascalex, datascaley, datax, datay)
    glUniformMatrix4fv(glGetUniformLocation(shader, "modelMatrix"), 1, GL_FALSE, trans)

    rot_x = pyrr.Matrix44.from_x_rotation(x_rot)
    rot_y = pyrr.Matrix44.from_y_rotation(y_rot)
    rot_z = pyrr.Matrix44.from_z_rotation(z_rot)
    glUniformMatrix4fv(glGetUniformLocation(shader, "viewMatrix"), 1, GL_FALSE, rot_x * rot_y * rot_z)

    glViewport(int(round(posX)), int(round(h - posY)), int(round(Xsize)), int(round(Ysize)))

    glDrawElements(GL_TRIANGLES, int(3 * Ntriangles), GL_UNSIGNED_INT, None)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    glViewport(0, 0, w, h)

def draw_all_data_charts(ort, prim_shader, DispMode, width, height, axis_vao):
    if len(ComputeGUI.session_parameters_dict["expr_result"]["data"])>0:
        all_data = np.array(ComputeGUI.session_parameters_dict["expr_result"]["data"])
        n = len(all_data[0])
        N=0
        is_visible = []
        for i in range(n):
            if ComputeGUI.session_parameters_dict["expr_result"]["table"][i][5] == "1":
                is_visible.append(i)
                N+=1
        iter = np.array(ComputeGUI.session_parameters_dict["expr_result"]["iter"], dtype=np.float32)

        min_iter = np.min(iter)
        max_iter = np.max(iter)

        aspect = 1
        global DataFrames
        DataFrames = []
        if DispMode == 0:
            Xspace = width * 0.9
            Yspace = height * 0.95
            conf = [0, 0, 0]
            for cols in range(1, N + 1):
                rows = np.ceil(N / cols)
                sx = min(Xspace / cols, Yspace / rows * aspect)
                if sx > conf[0]:
                    conf = [sx, cols, int(rows)]
            sizex, cols, rows = conf
            sizey = sizex / aspect
            offsetX = sizex / 14
            offsetY = sizey / 14
            sizex = sizex - 4 * offsetX
            sizey = sizey - 4 * offsetY


            for i in range(N):
                data = all_data[..., is_visible[i]]
                min_data = np.min(data)
                max_data = np.max(data)
                GridDims = [[min_iter, max_iter], [min_data, max_data]]
                label_ = ComputeGUI.session_parameters_dict["expr_result"]["table"][is_visible[i]][0]

                col = i % cols
                row = (i) // cols + 1
                Xpos = offsetX + col * (sizex + 4 * offsetX)
                Ypos = row * (sizey + 4 * offsetY) - offsetY


                DataFrames.append([[Xpos + offsetX, Ypos - offsetY - sizey], [Xpos + offsetX + sizex, Ypos - offsetY]])
                draw_data_chart(sizex, sizey, Xpos, Ypos, offsetX, offsetY, 1, label_, ort,
                                prim_shader, axis_vao, width, height, GridDims, data, iter)
        else:
            i = DispMode - 1
            if ComputeGUI.session_parameters_dict["expr_result"]["table"][i][5]=="1":
                Xspace = width * 0.9
                Yspace = height
                sizex = min(Xspace, Yspace * aspect)
                sizey = sizex / aspect
                offsetX = sizex / 14
                offsetY = sizey / 14
                sizex = sizex - 4 * offsetX
                sizey = sizey - 4 * offsetY

                Xpos = offsetX
                Ypos = sizey + 3 * offsetY
                data = all_data[..., i]
                min_data = np.min(data)
                max_data = np.max(data)
                GridDims = [[min_iter, max_iter], [min_data, max_data]]
                label_ = ComputeGUI.session_parameters_dict["expr_result"]["table"][i][0]


                DataFrames.append([[Xpos + offsetX, Ypos - offsetY - sizey], [Xpos + offsetX + sizex, Ypos - offsetY]])
                draw_data_chart(sizex, sizey, Xpos, Ypos, offsetX, offsetY, 1, label_, ort,
                                prim_shader, axis_vao, width, height, GridDims, data, iter)
def draw_data_chart(Xsize, Ysize, posX, posY, offsetX, offsetY, txtSize, label, ort, prim_shader,
                    axis_vao, w, h, GridDims, data, iter):

    draw_axis(Xsize, Ysize, posX, posY, offsetX, offsetY, GridDims, txtSize, label, ort, prim_shader, axis_vao)
    draw_chart(Xsize, Ysize, posX + offsetX, posY - offsetY, GridDims, prim_shader, w, h, data, iter)

def draw_chart(Xsize, Ysize, posX, posY, GridDims, chart_shader, w, h, data, iter):
    global zoom_scale, zoomx, zoomy
    zoom = zoom_scale
    glUseProgram(chart_shader)

    ort = ortho(0, Xsize, Ysize, 0, -1, 1)
    glUniformMatrix4fv(glGetUniformLocation(chart_shader, "projectionMatrix"), 1, GL_FALSE, ort)

    datax = - zoomx * Xsize * zoom
    datay = Ysize + zoomy * Ysize * zoom
    datascalex = Xsize  * zoom
    datascaley = -Ysize  * zoom

    trans = translate_and_scale(datascalex, datascaley, datax, datay, 0)
    glUniformMatrix4fv(glGetUniformLocation(chart_shader, "modelMatrix"), 1, GL_FALSE, trans)

    glUniformMatrix4fv(glGetUniformLocation(chart_shader, "viewMatrix"), 1, GL_FALSE, np.identity(4, dtype=np.float32))

    glViewport(int(round(posX)), int(round(h - posY)), int(round(Xsize)), int(round(Ysize)))

    trans = translate_and_scale(datascalex, datascaley, datax, datay, 0.5)
    glUniformMatrix4fv(glGetUniformLocation(chart_shader, "modelMatrix"), 1, GL_FALSE, trans)
    vertex_data = np.array([
        0, 0,
        1, 0,
        1, 1,
        0, 0,
        0, 1,
        1, 1], np.float32)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertex_data)
    glEnableVertexAttribArray(glGetAttribLocation(chart_shader, "position"))
    glUniform3fv(glGetUniformLocation(chart_shader, "color"), 1, np.array([1,1,1], np.float32))
    glDrawArrays(GL_TRIANGLES, 0, 6)
    glBindVertexArray(0)

    trans = translate_and_scale(datascalex, datascaley, datax, datay, 1)
    glUniformMatrix4fv(glGetUniformLocation(chart_shader, "modelMatrix"), 1, GL_FALSE, trans)

    vertex_data = []#[0,0,1,1]
    max_iter = GridDims[0][1]
    max_data = GridDims[1][1]
    min_iter = GridDims[0][0]
    min_data = GridDims[1][0]
    delta_iter = max_iter-min_iter
    delta_data = max_data-min_data

    for i in range(len(data)):
        vertex_data.extend([(iter[i]-min_iter)/delta_iter,(data[i]-min_data)/delta_data])
    vertex_data = np.array(vertex_data, np.float32)

    chart_vao = glGenVertexArrays(1)
    glBindVertexArray(chart_vao)

    chart_vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, chart_vbo)
    glBufferData(GL_ARRAY_BUFFER, vertex_data.nbytes, vertex_data, GL_STATIC_DRAW)

    position = glGetAttribLocation(chart_shader, 'position')
    glEnableVertexAttribArray(position)
    glVertexAttribPointer(position, 2, GL_FLOAT, GL_FALSE, 0, None)
    glBindBuffer(GL_ARRAY_BUFFER, 0)

    glUniform3fv(glGetUniformLocation(chart_shader, "color"), 1, np.array([1.0, 0.0, 0], np.float32))

    glDrawArrays(GL_LINE_STRIP, 0, len(vertex_data)//2)
    glBindVertexArray(0)
    glViewport(0, 0, w, h)


def generate_axis(N, offset, shader):
    # print("AxisObj",offset)
    vertex_data = [
        0, 0,
        1 + 2 * offset, 0,
        0, 0,
        0, -1 - 2 * offset]
    for i in range(N + 1):
        d = offset / 2
        x = offset + i / N
        vertex_data.extend([x, d, x, -d])
        y = -offset - i / N
        vertex_data.extend([-d, y, d, y])

    vertex_data = np.array(vertex_data, np.float32)
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, vertex_data.nbytes, vertex_data, GL_STATIC_DRAW)

    position = glGetAttribLocation(shader, 'position')
    glEnableVertexAttribArray(position)
    glVertexAttribPointer(position, 2, GL_FLOAT, GL_FALSE, 0, None)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)
    return vbo, vao


def draw_axis(Xsize, Ysize, posX, posY, offsetX, offsetY, GridDim, txtSize, label, ort, prim_shader, axis_vao):
    N = 10
    text_sizeX = offsetX / 2 / 48 * txtSize * 0.8
    text_symb_wX = 26 * text_sizeX
    text_symb_hX = text_sizeX * 48

    text_sizeY = offsetY / 2 / 48 * txtSize * 0.8
    text_symb_wY = 26 * text_sizeY
    text_symb_hY = text_sizeY * 48

    global zoom_scale, zoomx, zoomy
    deltaX = GridDim[0][1] - GridDim[0][0]
    deltaY = GridDim[1][1] - GridDim[1][0]
    MinAxX = GridDim[0][0] + deltaX * zoomx
    MinAxY = GridDim[1][0] + deltaY * zoomy
    MaxAxX = MinAxX + deltaX / zoom_scale  # GridDim[0][1]
    MaxAxY = MinAxY + deltaY / zoom_scale  # GridDim[1][1]
    xs = []
    ys = []
    for i in range(N + 1):
        xs.append(MinAxX + i / N * (MaxAxX - MinAxX))
        ys.append(MinAxY + i / N * (MaxAxY - MinAxY))
    MP_x, P_x, x_str = get_nice_numbers(np.array([MinAxX, MaxAxX]), xs, 3)
    MP_y, P_y, y_str = get_nice_numbers(np.array([MinAxY, MaxAxY]), ys, 3)
    if MP_x > 0:
        MP_x = "+" + str(round(MP_x, -P_x))
    elif MP_x == 0:
        MP_x = ""
    else:
        MP_x = str(round(MP_x, -P_x))
    if MP_y > 0:
        MP_y = "+" + str(round(MP_y, -P_y))
    elif MP_y == 0:
        MP_y = ""
    else:
        MP_y = str(round(MP_y, -P_y))


    for i in range(N + 1):
        x = offsetX + i / N * Xsize
        y = -offsetY - i / N * Ysize
        add_text([x_str[i], y_str[i]], [[0, 0, 0]]*2,
                 [[posX + x, posY + text_symb_hX, 0.5],
                  [posX - text_symb_hY * 0.15, posY + y - text_symb_hY * 0.15, 0.5]],
                 [text_sizeX, text_sizeY], [0, 90])

    add_text([f"e{P_x}{MP_x} X", f"e{P_y}{MP_y} Y", label], [[0, 0, 0]]*3,
             [[posX + Xsize + offsetX * 1.1, posY - offsetY / 10, 0.5],
                  [posX + text_symb_wY, posY - Ysize - 1.5 * offsetY, 0.5],
                  [posX + Xsize / 2 + offsetX, posY - Ysize - 1.5 * offsetY, 0.5]],
                  [min(text_sizeY, text_sizeX), min(text_sizeY, text_sizeX), max(text_sizeY, text_sizeX)], [0]*3)

    glUseProgram(prim_shader)
    glUniform3fv(glGetUniformLocation(prim_shader, "color"), 1, np.array([0.0, 0.0, 0], np.float32))
    trans = translate_and_scale(Xsize, Ysize, posX, posY, 0.25)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "viewMatrix"), 1, GL_FALSE, np.identity(4, dtype=np.float32))
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "modelMatrix"), 1, GL_FALSE, trans)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "projectionMatrix"), 1, GL_FALSE, ort)
    glBindVertexArray(axis_vao)
    glDrawArrays(GL_LINES, 0, 4 + (N+1)*4)
    glBindVertexArray(0)
def get_nice_numbers(x, y, n):
    delta = x[1] - x[0]
    MP = 0
    if delta > 0:
        if abs(x[0] / delta) > 10:
            MP = x[0]
    x1 = x - MP
    m = max(abs(x1))
    p = math.log10(m)
    if p > 0:
        p = int(p)
    else:
        p = math.floor(p)
    P = p - n + 1
    y_str = []
    for i in range(len(y)):
        y_str.append(f"{round((y[i] - MP) / 10 ** P)}")
    return MP, P, y_str

def draw_time(Time, dt_real, posX, posY, size):
    if Time <= 10e18:
        try:
            TimeTxt = str(round_to_n(Time, 3))
        except:
            TimeTxt = "0"
    else:
        TimeTxt = str(10e18)
    if dt_real <= 10e18:
        try:
            dtTxt = str(round_to_n(dt_real, 3))
        except:
            dtTxt = "0"
    else:
        dtTxt = str(10e18)
    add_text(f"Total time:\n{TimeTxt}\nTime step:\n{dtTxt}", [0, 0, 0], [posX, posY, 0.5], size, 0)

def draw_persistent_buttons(posX, posY, size, prim_shader, ort):
    Xsize=100*size
    Ysize=30*size
    glUseProgram(prim_shader)
    trans = translate_and_scale(1, -1, posX, posY, 0.55)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "viewMatrix"), 1, GL_FALSE, np.identity(4, dtype=np.float32))
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "modelMatrix"), 1, GL_FALSE, trans)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "projectionMatrix"), 1, GL_FALSE, ort)

    vertex_data = np.array([
        0, 0,
        Xsize, 0,
        Xsize, Ysize,
        0, 0,
        0, Ysize,
        Xsize, Ysize], np.float32)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertex_data)
    glEnableVertexAttribArray(glGetAttribLocation(prim_shader, "position"))
    glUniform3fv(glGetUniformLocation(prim_shader, "color"), 1, np.array([0.8, 0.8, 0.8], np.float32))
    glDrawArrays(GL_TRIANGLES, 0, len(vertex_data) // 2)

    global cur_tab
    if cur_tab=="plots":
        add_text("Chart mode", [0, 0, 0], [posX+6*size, posY-7*size, 0.56], size / 2.8, 0)
    elif cur_tab == "charts":
        add_text("Plot mode", [0, 0, 0], [posX + 6 * size, posY - 7 * size, 0.56], size / 2.5, 0)

def add_text(text, color, pos, size, rot):
    global Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots
    if isinstance(text,list):
        Texts.extend(text)
        Texts_Colors.extend(color)
        Texts_Coords.extend(pos)
        Texts_Sizes.extend(size)
        Texts_Rots.extend(rot)
    else:
        Texts.append(text)
        Texts_Colors.append(color)
        Texts_Coords.append(pos)
        Texts_Sizes.append(size)
        Texts_Rots.append(rot)
def draw_menu(Xsize, Ysize, posX, posY, Labels, ort, prim_shader):
    global cur_tab, menu_size_y
    N = 1
    n = 1
    if cur_tab=="plots":
        N = len(Labels)
        n = N+1
    elif cur_tab=="charts":
        if len(ComputeGUI.session_parameters_dict["expr_result"]["data"])!=0:
            N = len(ComputeGUI.session_parameters_dict["expr_result"]["data"][0])
            n = N+1
            for i in range(N):
                if ComputeGUI.session_parameters_dict["expr_result"]["table"][i][5]!="1":
                    n -=1

    #text_size_px = 22
    text_size = 0.98/48 * Ysize  # *text_size_px/22
    text_symb_w = 26 * text_size  # text_size<Xsize/12/26 text_size<0.8*Ysize/((N+2)+0.8)/48
    #text_symb_h = text_size * 48
    dy = Ysize
    y = posY
    x_text_margin=text_symb_w/3
    x = posX+x_text_margin
    if cur_tab=="plots":
        for i in range(N + 1):
            y += dy
            if i != 0:
                txt = Labels[i - 1]
            else:
                txt = "All"
            max_text_symb_w = (Xsize - x_text_margin * 2) / len(txt)
            size = text_size
            if max_text_symb_w<text_symb_w:
                size = max_text_symb_w/26
            add_text(txt, [0, 0, 0], [x, y, 0.7], size, 0)
    elif cur_tab=="charts":
        if len(ComputeGUI.session_parameters_dict["expr_result"]["data"])!=0:
            for i in range(N + 1):
                is_visible=True
                if i != 0:
                    #print(i-1,ComputeGUI.session_parameters_dict["expr_result"]["table"])
                    txt = ComputeGUI.session_parameters_dict["expr_result"]["table"][i-1][0]
                    if ComputeGUI.session_parameters_dict["expr_result"]["table"][i-1][5]!="1":
                        is_visible=False
                else:
                    txt = "All"
                if is_visible:
                    y += dy
                    max_text_symb_w = (Xsize - x_text_margin * 2) / len(txt)
                    size = text_size
                    if max_text_symb_w < text_symb_w:
                        size = max_text_symb_w / 26
                    add_text(txt, [0, 0, 0], [x, y, 0.7], size, 0)


    menu_size_y = Ysize * n
    glUseProgram(prim_shader)
    trans = translate_and_scale(1, 1, posX, posY, 0.59)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "viewMatrix"), 1, GL_FALSE, np.identity(4, dtype=np.float32))
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "modelMatrix"), 1, GL_FALSE, trans)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "projectionMatrix"), 1, GL_FALSE, ort)

    y_margin_up = 0
    y_margin_down = 14 * Ysize/30
    vertex_data = np.array([
        0, -y_margin_up,
        Xsize, -y_margin_up,
        Xsize, menu_size_y+y_margin_down,
        0, -y_margin_up,
        0, menu_size_y+y_margin_down,
        Xsize, menu_size_y+y_margin_down], np.float32)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertex_data)
    glEnableVertexAttribArray(glGetAttribLocation(prim_shader, "position"))
    glUniform3fv(glGetUniformLocation(prim_shader, "color"), 1, np.array([0.9, 0.9, 0.9], np.float32))
    glDrawArrays(GL_TRIANGLES, 0, 6)

    trans = translate_and_scale(1, 1, posX, posY, 0.58)
    glUniformMatrix4fv(glGetUniformLocation(prim_shader, "modelMatrix"), 1, GL_FALSE, trans)
    vertex_data = np.array([
        -4, -4-y_margin_up,
        Xsize + 4, -4-y_margin_up,
        Xsize + 4, menu_size_y + 4+y_margin_down,
        -4, -4-y_margin_up,
        -4, menu_size_y + 4+y_margin_down,
        Xsize + 4, menu_size_y + 4+y_margin_down], np.float32)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertex_data)
    glEnableVertexAttribArray(glGetAttribLocation(prim_shader, "position"))
    glUniform3fv(glGetUniformLocation(prim_shader, "color"), 1, np.array([0.8, 0.8, 0.8], np.float32))
    glDrawArrays(GL_TRIANGLES, 0, 6)

def module_init():
    global Compute, save_image_start_available,image_queue,save_thread,save_images_finished,images_sequence,images_path,queue_end_set
    Compute=ComputeGUI.Compute
    save_image_start_available=False
    queue_end_set=False
    image_queue = queue.Queue()
    save_thread = None
    save_images_finished = False
    images_sequence = [[]]
    images_path = ""
    with open(PROGRAM_DIR/'CUDAC_Kernels'/'CUDAC_General_Kernels.cu', 'r') as file:
        Module_CUDAC_general = file.read()
    module_general = cp.RawModule(code=Module_CUDAC_general)
    global minmax_constrained_kernel, minmax_kernel,minmax_init, unpack_minmax
    minmax_kernel = module_general.get_function('minmax_kernel')
    minmax_init = module_general.get_function('minmax_init')
    unpack_minmax = module_general.get_function('unpack_minmax')
    global result_min_ord,result_max_ord,result_min,result_max
    result_min_ord = cp.empty(1, dtype=cp.uint32)
    result_max_ord = cp.empty(1, dtype=cp.uint32)
    result_min = cp.empty(1, dtype=cp.float32)
    result_max = cp.empty(1, dtype=cp.float32)
    minmax_constrained_kernel = module_general.get_function('minmax_constrained_kernel')
    global cur_tab
    cur_tab="plots"
def create_buffers(vertex_buffer, index_buffer,DataSets, color_map):
    clear_memory(vertex_buffer, index_buffer,DataSets)
    N = len(Compute.labels)
    DataSets = []
    Ntriangles, Nvert = len(Compute.Ui), len(Compute.Uv)
    vertex_buffer, index_buffer = setup_buffers(Ntriangles, Nvert)
    update_vertices_and_index(vertex_buffer, Compute.Uv, index_buffer, Compute.Ui)
    for i in range(N):
        color_buffer, color_texture, vao = setup_color_buffers(Ntriangles)
        update_color(color_buffer, Compute.Uc[i])
        DataSets.append(
            [vertex_buffer, index_buffer, color_buffer, color_texture, vao, Ntriangles, Nvert, Compute.labels[i],
             Compute.GridDim, color_map])
    return DataSets, vertex_buffer, index_buffer, N
def set_shader_color_map(shader, color_map):
    color_map_= copy.deepcopy(color_map)
    len_color_map=len(color_map_)
    glUseProgram(shader)
    glUniform1i(glGetUniformLocation(shader, "n_colors"),len_color_map)
    color_map_.extend([[255, 255, 255]] * (40 - len_color_map))
    #color_map=color_map[::-1]
    #print(color_map)
    color_map_= np.array(color_map_, dtype=np.float32)
    glUniform3fv(glGetUniformLocation(shader, "colors"), len_color_map, color_map_)
def visual():
    global save_image_start_available, image_queue, save_thread, queue_end_set, cur_tab, width

    if not glfw.init():
        return
    title = "EulerFVM2D Visual"
    width, height = 800, 800
    window = glfw.create_window(width, height, title, None, None)

    if not window:
        glfw.terminate()
        return

    glfw.make_context_current(window)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    global zoom_scale, DataFrames, zoomx, zoomy
    DataFrames = [[[0, 0], [10, 10]]]
    zoomx, zoomy = 0, 0
    zoom_scale = 1.0
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_cursor_pos_callback(window, cursor_position_callback)
    global DragEvent, last_pos_x, last_pos_y
    DragEvent = False
    last_pos_x, last_pos_y = 0, 0
    glfw.swap_interval(0)

    shader = OpenGL.GL.shaders.compileProgram(
        OpenGL.GL.shaders.compileShader(VERTEX_SHADER, GL_VERTEX_SHADER),
        OpenGL.GL.shaders.compileShader(FLOW_FRAGMENT_SHADER, GL_FRAGMENT_SHADER),
        OpenGL.GL.shaders.compileShader(GEOMETRY_SHADER, GL_GEOMETRY_SHADER),
    )
    prim_shader = OpenGL.GL.shaders.compileProgram(
        OpenGL.GL.shaders.compileShader(PRIM_VERTEX_SHADER, GL_VERTEX_SHADER),
        OpenGL.GL.shaders.compileShader(PRIM_FRAGMENT_SHADER, GL_FRAGMENT_SHADER),
    )
    bulk_text_renderer = TextRenderer(font_size=48)
    bulk_text_shader=bulk_text_renderer.shader_program

    axis_vbo, axis_vao = generate_axis(10, 0.1, prim_shader)

    glUseProgram(shader)
    global no_data,setup_buffers_flag


    N=0
    vertex_buffer, index_buffer, DataSets=[],[],[]


    fps = 0
    nframes = 0
    last_time = glfw.get_time()

    glEnable(GL_DEPTH_TEST)
    view_matrix = np.identity(4, dtype=np.float32)
    glUniformMatrix4fv(glGetUniformLocation(shader, "viewMatrix"), 1, GL_FALSE, view_matrix)

    color_map = [[0, 0, 0],[1, 1, 1]]
    set_shader_color_map(shader, color_map)
    glUniform1f(glGetUniformLocation(shader, "min"), 1)
    glUniform1f(glGetUniformLocation(shader, "max"), 2)

    W, H = glfw.get_window_size(window)
    du = False
    global menu_x, menu_y, menu_visible, menu_size_x, menu_size_y, DispMode
    menu_x, menu_y = 0, 0
    menu_size_x, menu_size_y = 0, 0
    menu_visible = False
    LT = glfw.get_time()
    DispMode = 0


    global Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots
    Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots = [], [], [], [], []
    image_queue_msg_timer=time.time()
    while not glfw.window_should_close(window):
        t = glfw.get_time()
        deltat = t - last_time
        nframes += 1
        if deltat >= 1.0:
            fps = nframes / deltat
            last_time = t
            nframes = 0
        if ComputeGUI.session_parameters_dict["buffers_ready_to_load"]:
            DataSets, vertex_buffer, index_buffer, N=create_buffers(vertex_buffer, index_buffer, DataSets, color_map)
            start_image_capture()
            ComputeGUI.session_parameters_dict["buffers_ready_to_load"]=False
            ComputeGUI.session_parameters_dict["visual_await_compute"]=False
        elif ComputeGUI.session_parameters_dict["visual_await_compute"]:
            time.sleep(0.02)
        else:
            width, height = glfw.get_window_size(window)
            if width < 10:
                width = 10
            if height < 10:
                height = 10
            if ComputeGUI.session_parameters_dict["visual_data_update_ready"]:
                for i in range(N):
                    vertex_buffer, index_buffer, color_buffer, color_texture, vao, Ntriangles_, Nvert_, label_, GridDim_, colors_ = \
                    DataSets[i]
                    update_color(color_buffer, Compute.Uc[i])
                du = True
            if du or width != W or height != H or glfw.get_time() - LT > 0.03:
                LT = glfw.get_time()
                nframes += 1
                W, H = width, height
                ort = ortho(0, width, height, 0, -1, 1)
                set_color_map(shader,DataSets)
                Uminmax=compute_min_max(Compute.GridDim, zoom_scale, zoomx, zoomy)
                if ComputeGUI.session_parameters_dict["image_saving_working"] and du:
                    draw_save_images(ort, prim_shader, shader, Uminmax, DataSets, Compute.GridDim, N,
                                     width, height, Compute.Time, Compute.dt_real, axis_vao, bulk_text_shader, bulk_text_renderer)
                if du:
                    ComputeGUI.session_parameters_dict["visual_data_update_ready"] = False
                    du = False
                glClearColor(0.9, 0.9, 0.9, 1.0)
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
                glViewport(0, 0, width, height)

                draw_time(Compute.Time, Compute.dt_real, width * 0.9, 100, 1 / 2600 * width)
                draw_persistent_buttons(width-130, 50, 1, prim_shader, ort)
                if cur_tab=="plots":
                    draw_all_data_plots(ort, prim_shader, shader, Uminmax, DataSets, DispMode, Compute.GridDim,
                                        N, width, height, axis_vao)
                elif cur_tab=="charts":
                    draw_all_data_charts(ort, prim_shader, DispMode, width, height, axis_vao)

                if menu_visible:
                    menu_size_x, menu_size_y = 100, 20
                    draw_menu(menu_size_x, menu_size_y, menu_x, menu_y, Compute.labels, ort, prim_shader)
                glUseProgram(bulk_text_shader)
                glUniformMatrix4fv(glGetUniformLocation(bulk_text_shader, "projection"), 1, GL_FALSE, ort)
                bulk_text_renderer.render(Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots)
                # print(Texts)
                # print(Texts_Coords)
                # print(Texts_Sizes)
                # print(Texts, Texts_Colors,Texts_Coords, Texts_Sizes, Texts_Rots)
                Texts, Texts_Colors, Texts_Coords, Texts_Sizes, Texts_Rots = [], [], [], [], []
                glfw.swap_buffers(window)
            else:
                time.sleep(0.005)

            if ComputeGUI.session_parameters_dict["image_saving_working"] and ComputeGUI.session_parameters_dict["computation_stopped"]:
                if not queue_end_set:
                    image_queue.put((None, None, None, None))
                    queue_end_set=True
                if time.time()-image_queue_msg_timer>2:
                    print(f"Saving images: {image_queue.qsize()} in queue...")
                    image_queue_msg_timer = time.time()
            if save_images_finished and ComputeGUI.session_parameters_dict["image_saving_working"]:
                save_thread.join()
                ComputeGUI.session_parameters_dict["image_saving_working"]=False
        glfw.set_window_title(window, f"{title} ({fps:.1f} fps)")
        glfw.poll_events()
    clear_memory(index_buffer, vertex_buffer, DataSets)
    glDeleteBuffers(1, [axis_vbo])
    glDeleteVertexArrays(1, [axis_vao])
    glfw.terminate()

def clear_memory(index_buffer,vertex_buffer,DataSets):
    try:
        index_buffer.unregister()
        vertex_buffer.unregister()
        for i in range(len(DataSets)):
            color_buffer, color_texture, vao = DataSets[i][2], DataSets[i][3], DataSets[i][4]
            color_buffer.unregister()
            glDeleteTextures(1, [color_texture])
            glDeleteVertexArrays(1, [vao])
    except:
        pass

def start_image_capture():
    global save_images_finished,save_thread,frame_rate,images_path,images_sequence, queue_end_set
    if ComputeGUI.saveable_parameters_dict["image_capture"] and ComputeGUI.saveable_parameters_dict["display"] and not ComputeGUI.session_parameters_dict["image_saving_working"]:
        try:
            frame_rate=int(ComputeGUI.saveable_parameters_dict["fps"])
        except:
            frame_rate = 10
        images_path= ComputeGUI.saveable_parameters_dict["image_directory"].replace("%username%",os.getenv('USERNAME'))
        os.makedirs(images_path, exist_ok=True)
        images_sequence = [[] for i in range(len(Compute.labels) + 1)]
        save_thread = threading.Thread(target=save_images, daemon=True)
        save_thread.start()
        ComputeGUI.session_parameters_dict["image_saving_working"]=True
        queue_end_set=False
        save_images_finished=False

def compute_min_max(GridDim, zoom, zoomx, zoomy):
    Uminmax = []
    n_plots = len(Compute.Uc)
    nc = len(Compute.Uc[0])
    if ComputeGUI.saveable_parameters_dict["colormap_mode"]=="Manual":
        try:
            min_val = float(ComputeGUI.saveable_parameters_dict["cm_value_min"])
            max_val = float(ComputeGUI.saveable_parameters_dict["cm_value_max"])
        except:
            min_val = 0
            max_val = 100
        for i in range(n_plots):
            Uminmax.append([min_val,max_val])
    elif ComputeGUI.saveable_parameters_dict["colormap_mode"]=="Global":
        for i in range(n_plots):
            n = Compute.Uc[i].size
            block = 256
            sm = cp.cuda.runtime.getDeviceProperties(0)['multiProcessorCount']
            grid = min((n + block - 1) // block, 8 * sm)
            minmax_init((1,), (1,), (result_min_ord, result_max_ord, result_min, result_max))
            minmax_kernel((grid,), (block,),(Compute.Uc[i], np.uint32(n), result_min_ord, result_max_ord))
            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, result_min, result_max))
            Uminmax.append([result_min.item(),result_max.item()])
    elif ComputeGUI.saveable_parameters_dict["colormap_mode"] == "Local":
        min_x, max_x = np.float32(GridDim[0][0] + zoomx * (GridDim[0][1] - GridDim[0][0])), np.float32(
            GridDim[0][0] + (zoomx + 1 / zoom) * (GridDim[0][1] - GridDim[0][0]))
        min_y, max_y = np.float32(GridDim[1][0] + zoomy * (GridDim[1][1] - GridDim[1][0])), np.float32(
            GridDim[1][0] + (zoomy + 1 / zoom) * (GridDim[1][1] - GridDim[1][0]))

        for i in range(n_plots):
            n = Compute.Uc[i].size
            block = 256
            sm = cp.cuda.runtime.getDeviceProperties(0)['multiProcessorCount']
            grid = min((n + block - 1) // block, 8 * sm)
            minmax_init((1,), (1,), (result_min_ord, result_max_ord, result_min, result_max))
            minmax_constrained_kernel((grid,), (block,),(Compute.Uc[i], np.uint32(n), Compute.cell_centres_cp, min_x, max_x, min_y, max_y, result_min_ord, result_max_ord))
            unpack_minmax((1,), (1,), (result_min_ord, result_max_ord, result_min, result_max))
            Uminmax.append([result_min.item(), result_max.item()])
    return Uminmax

def set_color_map(shader,DataSets):
    color_map=copy.deepcopy(ComputeGUI.session_parameters_dict["color_maps"][ComputeGUI.saveable_parameters_dict["colormap"]])
    for i in range(len(color_map)):
        for j in range(3):
            color_map[i][j] = color_map[i][j] / 255
    set_shader_color_map(shader, color_map)
    for i in range(len(DataSets)):
        DataSets[i][9]=color_map
