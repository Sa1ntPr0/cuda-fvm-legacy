import numba
import numpy as np
from OpenGL.GL import *
import OpenGL.GL.shaders
import freetype
import os
from pathlib import Path

DEFAULT_FONT = str(Path(os.environ.get("SystemRoot", r"C:\Windows"))/"Fonts"/"arial.ttf")

BULK_TEXT_VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 vertex_pos; //  x,y,z
layout (location = 1) in vec3 vertex_rot; // x0,y0,rot
layout (location = 2) in vec3 vertex_color; // color
layout (location = 3) in vec2 vertex_tex; // texCoord
out vec3 fragColor;
out vec2 TexCoords;


uniform mat4 projection;
uniform vec2 pixelToWorld;

void main()
{
    float angleRad = radians(vertex_rot.z);
    mat4 rotationZ = mat4(
        cos(angleRad), -sin(angleRad), 0.0, 0.0,
        sin(angleRad), cos(angleRad), 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
    vec4 p_world_local = rotationZ * vec4(vertex_pos.x * pixelToWorld.x, vertex_pos.y * pixelToWorld.y, vertex_pos.z, 1.0);
    gl_Position = projection*(vec4(vertex_rot.xy,0.0,0.0)+p_world_local);
    fragColor = vertex_color;
    TexCoords = vertex_tex;
}
"""

BULK_TEXT_FRAGMENT_SHADER = """
#version 330 core
in vec2 TexCoords;
in vec3 fragColor;
out vec4 color;

uniform sampler2D text;

void main()
{    
    color = vec4(fragColor, texture(text, TexCoords).r);
}
"""
class TextRenderer:
    def __init__(self, font=DEFAULT_FONT,font_size=48,size_factor=1):
        texture_atlas_id, character_data, atlas_width, atlas_height = create_font_atlas(font=font, font_size=font_size)
        self.shader_program = OpenGL.GL.shaders.compileProgram(
            OpenGL.GL.shaders.compileShader(BULK_TEXT_VERTEX_SHADER, GL_VERTEX_SHADER),
            OpenGL.GL.shaders.compileShader(BULK_TEXT_FRAGMENT_SHADER, GL_FRAGMENT_SHADER),
        )
        glUseProgram(self.shader_program)
        self.size_factor=size_factor
        glUniformMatrix4fv(glGetUniformLocation(self.shader_program, "projection"), 1, GL_FALSE, np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ], dtype=np.float32))
        glUniform2f(glGetUniformLocation(self.shader_program, "pixelToWorld"), 1,1)

        self.texture_atlas_id = texture_atlas_id
        self.character_data = character_data

        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindTexture(GL_TEXTURE_2D, self.texture_atlas_id)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)

        stride = 11 * sizeof(GLfloat)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * sizeof(GLfloat)))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * sizeof(GLfloat)))
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(9 * sizeof(GLfloat)))

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glUseProgram(0)
    def change_projection(self, pr_mat):
        glUseProgram(self.shader_program)
        glUniformMatrix4fv(glGetUniformLocation(self.shader_program, "projection"), 1, GL_FALSE, pr_mat)
        glUseProgram(0)
    def change_pixelToWorld(self,sx,sy):
        glUseProgram(self.shader_program)
        glUniform2f(glGetUniformLocation(self.shader_program, "pixelToWorld"), sx,sy)
        glUseProgram(0)

    def render(self, texts, text_colors, text_positions, text_sizes, text_rots,pr_mat=None):
        if len(texts)>0:
            #tm=time.time()

            cons_lens = np.empty(len(texts)+1, dtype=np.int32)
            cons_lens[0]=0

            lens = np.fromiter((len(txt) for txt in texts), dtype=np.int32, count=len(texts))
            np.cumsum(lens, out=cons_lens[1:])
            total_len=cons_lens[-1]

            b_list = [t.encode('ascii', 'replace') for t in texts]

            blob = b''.join(b_list)
            codes = np.frombuffer(blob, dtype=np.uint8).copy()
            #print("cons_lens", tm - time.time())
            #tm=time.time()
            vertices = np.zeros((total_len * 44,), dtype=np.float32)
            #print("vert", tm - time.time())
            #tm = time.time()
            chr_data_batch_njit(vertices,cons_lens,codes, self.character_data, np.asarray(text_positions, dtype=np.float32), np.asarray(text_colors, dtype=np.float32), np.asarray(text_sizes, dtype=np.float32)*self.size_factor, np.asarray(text_rots, dtype=np.float32))

            #print("njit",tm-time.time())

            #tm = time.time()
            indices=make_indices(total_len)
            #print("np",tm - time.time())
            #tm = time.time()
            glUseProgram(self.shader_program)
            if pr_mat:
                glUniformMatrix4fv(glGetUniformLocation(self.shader_program, "projection"), 1, GL_FALSE, pr_mat)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.texture_atlas_id)
            glBindVertexArray(self.vao)

            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_DYNAMIC_DRAW)

            glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
            glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_DYNAMIC_DRAW)
            #print("buffs",tm - time.time())
            #tm = time.time()
            glDrawElements(GL_TRIANGLES, indices.size, GL_UNSIGNED_INT, ctypes.c_void_p(0))
            #print("draw call",tm - time.time())
            glBindVertexArray(0)
            glBindBuffer(GL_ARRAY_BUFFER, 0)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
            glBindTexture(GL_TEXTURE_2D, 0)
            glDisable(GL_BLEND)
            glUseProgram(0)
            #print("unbind",tm - time.time())
@numba.njit(fastmath=True)
def make_indices(n):
    out = np.empty(n * 6, dtype=np.uint32)
    k = 0
    for i in range(n):
        b = np.uint32(i * 4)
        out[k]   = b + 0
        out[k+1] = b + 1
        out[k+2] = b + 2
        out[k+3] = b + 0
        out[k+4] = b + 2
        out[k+5] = b + 3
        k += 6
    return out
@numba.njit(fastmath=True,parallel=True)
def chr_data_batch_njit(vertices, cons_lens,codes, character_data, text_positions, text_colors, text_sizes, text_rots):
    for k in numba.prange(text_positions.shape[0]):
        i=cons_lens[k]
        scale=text_sizes[k]
        rot=text_rots[k]
        x0, y0, z = text_positions[k]
        x_offset, y_offset = 0.0, 0.0
        r, g, b = text_colors[k]
        for j in range(cons_lens[k],cons_lens[k+1]):
            idx = 44 * i
            sym_ord = codes[j]
            if sym_ord != 10:
                tx, ty, tw, th, w, h, x, y, advance = character_data[sym_ord]
                w = w * scale
                h = h * scale
                x = x * scale + x_offset
                y = y_offset - y * scale
                ty0=ty
                ty1=ty + th
                vertices[idx], vertices[idx + 1], vertices[idx + 2] = x + w, y, z
                vertices[idx + 3], vertices[idx + 4], vertices[idx + 5] = x0, y0, rot
                vertices[idx + 6], vertices[idx + 7], vertices[idx + 8] = r, g, b
                vertices[idx + 9], vertices[idx + 10] = tx + tw, ty0
                vertices[idx + 11], vertices[idx + 12], vertices[idx + 13] = x + w, y + h, z
                vertices[idx + 14], vertices[idx + 15], vertices[idx + 16] = x0, y0, rot
                vertices[idx + 17], vertices[idx + 18], vertices[idx + 19] = r, g, b
                vertices[idx + 20], vertices[idx + 21] = tx + tw, ty1
                vertices[idx + 22], vertices[idx + 23], vertices[idx + 24] = x, y + h, z
                vertices[idx + 25], vertices[idx + 26], vertices[idx + 27] = x0, y0, rot
                vertices[idx + 28], vertices[idx + 29], vertices[idx + 30] = r, g, b
                vertices[idx + 31], vertices[idx + 32] = tx, ty1
                vertices[idx + 33], vertices[idx + 34], vertices[idx + 35] = x, y, z
                vertices[idx + 36], vertices[idx + 37], vertices[idx + 38] = x0, y0, rot
                vertices[idx + 39], vertices[idx + 40], vertices[idx + 41] = r, g, b
                vertices[idx + 42], vertices[idx + 43] = tx, ty0
                x_offset += (advance / 64) * scale
            else:
                y_offset += 48 * scale
                x_offset = 0
            i += 1
def create_font_atlas(font=DEFAULT_FONT,font_size=48):
    face = freetype.Face(font)
    face.set_pixel_sizes(0, font_size)

    ascii_start = 0
    ascii_end = 256
    characters = []

    total_width = 0
    max_height = 0
    for char_code in range(ascii_start, ascii_end):
        face.load_char(chr(char_code), freetype.FT_LOAD_RENDER)
        bitmap = face.glyph.bitmap
        buffer = bitmap.buffer
        bitmap_top = face.glyph.bitmap_top if face.glyph.bitmap_top > 0 else bitmap.rows
        characters.append(
            (char_code, bitmap.width, bitmap.rows, buffer, face.glyph.bitmap_left, bitmap_top, face.glyph.advance.x))
        total_width += bitmap.width
        max_height = max(max_height, bitmap.rows)

    atlas_width = total_width
    atlas_height = max_height

    atlas_texture = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, atlas_texture)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, atlas_width, atlas_height, 0, GL_RED, GL_UNSIGNED_BYTE, None)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

    x_offset = 0
    textures = np.zeros((ascii_end - ascii_start, 9), np.float32)
    for char_code, width, rows, buffer, bitmap_left, bitmap_top, advance in characters:
        glTexSubImage2D(GL_TEXTURE_2D, 0, x_offset, 0, width, rows, GL_RED, GL_UNSIGNED_BYTE, buffer)
        tx = x_offset / atlas_width
        ty = 0
        tw = width / atlas_width
        th = rows / atlas_height
        r = 0.016
        tx = tx + tw * r
        tw = tw * (1 - 2 * r)
        textures[char_code] = tx, ty, tw, th, width, rows, bitmap_left, bitmap_top, advance
        x_offset += width

    glBindTexture(GL_TEXTURE_2D, 0)

    return atlas_texture, textures, atlas_width, atlas_height