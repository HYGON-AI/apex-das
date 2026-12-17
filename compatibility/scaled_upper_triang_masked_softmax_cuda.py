import sys
import importlib
import threading

class _ScaledUpperTriangMaskedSoftmaxCudaModule:
    def __init__(self):
        self._loaded_module = None
        self._loading = False
        self._lock = threading.RLock()

    def _load_module(self):
        if self._loaded_module is not None:
            return self._loaded_module

        with self._lock:
            if self._loaded_module is not None:
                return self._loaded_module
            if self._loading:
                raise ImportError(f"Recursive loading of {__name__}")

            self._loading = True
            try:
                apex_op_builder = importlib.import_module('apex.op_builder')
                name = 'ScaledUpperTriangMaskedSoftmaxCudaBuilder'
                builder = getattr(apex_op_builder, name)
                self._loaded_module = builder().load()
            except Exception as e:
                raise ImportError(f"Failed to load scaled_upper_triang_masked_softmax_cuda : {e}") from e
            finally:
                self._loading = False
            return self._loaded_module

    def __getattr__(self, name_attr):
        if name_attr.startswith("_"):
            raise AttributeError(f"module scaled_upper_triang_masked_softmax_cuda has no attribute '{name_attr}'")
        return getattr(self._load_module(), name_attr)

    def __dir__(self):
        try:
            return dir(self._load_module())
        except:
            return []

    def __repr__(self):
        return "<module 'scaled_upper_triang_masked_softmax_cuda'>"

sys.modules[__name__] = _ScaledUpperTriangMaskedSoftmaxCudaModule()