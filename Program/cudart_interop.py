import cupy as cp
from cuda import cudart

def check_cudart_err(args):
    if isinstance(args, tuple):
        if len(args)>1:
            err, *rest = args
            if len(rest)==1:
                rest=rest[0]
        else:
            err, rest = args[0], None
    else:
        err, rest = args, None
    if err != 0:
        try:
            msg = cudart.cudaGetErrorString(err)
        except Exception:
            msg = f"CUDA error {err}"
        raise RuntimeError(msg)
    return rest

class CudaOpenGLMappedBuffer:
    def __init__(self, gl_buffer, flags=0, reg=True):
        self._gl_buffer = int(gl_buffer)
        self._flags = int(flags)
        self._graphics_resource = None
        self._cuda_buffer = None
        if reg:
            self.register()

    @property
    def gl_buffer(self):
        return self._gl_buffer

    @property
    def cuda_buffer(self):
        assert self.mapped
        return self._cuda_buffer

    @property
    def graphics_resource(self):
        assert self.registered
        return self._graphics_resource

    @property
    def registered(self):
        return self._graphics_resource is not None

    @property
    def mapped(self):
        return self._cuda_buffer is not None

    def __enter__(self):
        return self.map()

    def __exit__(self, exc_type, exc_value, trace):
        self.unmap()
        return False

    def __del__(self):
        self.unregister()

    def register(self):
        if self.registered:
            return self._graphics_resource
        self._graphics_resource = check_cudart_err(cudart.cudaGraphicsGLRegisterBuffer(self._gl_buffer, self._flags))
        return self._graphics_resource

    def unregister(self):
        if not self.registered:
            return self
        self.unmap()
        check_cudart_err(cudart.cudaGraphicsUnregisterResource(self._graphics_resource))
        self._graphics_resource = None
        return self

    def map(self, stream=None):
        if not self.registered:
            raise RuntimeError("Cannot map an unregistered buffer.")
        if self.mapped:
            return self._cuda_buffer
        check_cudart_err(cudart.cudaGraphicsMapResources(1, self._graphics_resource, stream))
        ptr, size = check_cudart_err(cudart.cudaGraphicsResourceGetMappedPointer(self._graphics_resource))
        self._cuda_buffer = cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr, size, self), 0)
        return self._cuda_buffer

    def unmap(self, stream=None):
        if not self.registered:
            raise RuntimeError("Cannot unmap an unregistered.")
        if not self.mapped:
            return self
        check_cudart_err(cudart.cudaGraphicsUnmapResources(1, self._graphics_resource, stream))
        self._cuda_buffer=None
        return self

class CudaOpenGLMappedArray(CudaOpenGLMappedBuffer):
    def __init__(self, dtype, shape, gl_buffer, flags=0, strides=None, order='C'):
        super().__init__(gl_buffer, flags)
        self._dtype = dtype
        self._shape = shape
        self._strides = strides
        self._order = order

    @property
    def cuda_array(self):
        assert self.mapped
        return cp.ndarray(
            shape=self._shape,
            dtype=self._dtype,
            strides=self._strides,
            order=self._order,
            memptr=self._cuda_buffer,
        )

    def map(self, *args, **kwargs):
        super().map(*args, **kwargs)
        return self.cuda_array

class CudaOpenGLMappedImage(CudaOpenGLMappedBuffer):
    def __init__(self, gl_texture, target, flags=0, mip_level=0, array_layer=0):
        super().__init__(gl_texture, flags,reg=False)
        self._target = int(target)
        self._mip = int(mip_level)
        self._layer = int(array_layer)
        self.register()

    def register(self):
        if self.registered:
            return self._graphics_resource
        self._graphics_resource = check_cudart_err(cudart.cudaGraphicsGLRegisterImage(self._gl_buffer, self._target, self._flags))
        return self._graphics_resource

    def map(self, stream=None):
        if not self.registered:
            raise RuntimeError("Cannot map unregistered buffer.")
        if self.mapped:
            return self._cuda_buffer
        check_cudart_err(cudart.cudaGraphicsMapResources(1, self._graphics_resource, stream))
        self._cuda_buffer = check_cudart_err(cudart.cudaGraphicsSubResourceGetMappedArray(self._graphics_resource, self._mip, self._layer))
        return self._cuda_buffer

class CudaOpenGLMappedTexture2D(CudaOpenGLMappedImage):
    def __init__(self, dtype, shape, gl_texture, target, flags=0, *, mip_level=0, array_layer=0):
        super().__init__(gl_texture, target, flags, mip_level, array_layer)
        self._dtype = cp.dtype(dtype)
        self._shape = tuple(shape)

    @staticmethod
    def _norm_shape(shape):
        if len(shape) == 2:
            return (shape[0], shape[1], 1)
        if len(shape) == 3:
            return tuple(shape)
        raise ValueError("shape must be (H,W) or (H,W,C)")

    def copy_from(self, src, stream = None):
        if not self.mapped:
            raise RuntimeError("Image must be mapped before copy_from.")

        H, W, C = self._norm_shape(self._shape)
        if src.dtype != self._dtype:
            raise TypeError(f"dtype mismatch: src {src.dtype} != {self._dtype}")

        if not((C == 1 and src.ndim == 2) or (src.ndim == 3 and src.shape == (H, W, C))):
            raise ValueError(f"shape mismatch: src {tuple(src.shape)} vs expected {(H,W) if C==1 else (H,W,C)}")

        src_c = cp.ascontiguousarray(src)
        row_bytes = W * self._dtype.itemsize * C
        pitch = src_c.strides[0]

        kind = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        if stream is None:
            check_cudart_err(cudart.cudaMemcpy2DToArray(self._cuda_buffer, 0, 0, int(src_c.data.ptr), pitch, row_bytes, H, kind))
        else:
            check_cudart_err(cudart.cudaMemcpy2DToArrayAsync(self._cuda_buffer, 0, 0, int(src_c.data.ptr), pitch, row_bytes, H, kind, int(stream.ptr)))
        return self