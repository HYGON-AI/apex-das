import sys
import importlib
import threading

class _MLPCudaModule:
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
                #import the builder
                apex_op_builder = importlib.import_module('apex.op_builder')
                mlp_builder = getattr(apex_op_builder, 'MlpBuilder')

                #load the module
                self._loaded_module = mlp_builder().load()
            except Exception as e:
                raise ImportError(f"Failed to load mlp_cuda : {e}") from e
            finally:
                self._loading = False
            return self._loaded_module
    
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(f"module mlp_cuda has no attribute '{name}'")
        
        module = self._load_module()
        return getattr(module, name)

    def __dir__(self):
        try:
            module = self._load_module()
            return dir(module)
        except:
            return []
        
    def __repr__(self):
        return "<module 'mlp_cuda'>"
    
#replace module with lazy loader
sys.modules[__name__] = _MLPCudaModule()