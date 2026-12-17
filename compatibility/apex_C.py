import sys
import importlib
import threading

class _ApexCModule:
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
                builder = getattr(apex_op_builder, 'ApexCBuilder')
                self._loaded_module = builder().load()
            except Exception as e:
                raise ImportError(f"Failed to load apex_C : {e}") from e
            finally:
                self._loading = False
            return self._loaded_module

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(f"module apex_C has no attribute '{name}'")
        return getattr(self._load_module(), name)

    def __dir__(self):
        try:
            return dir(self._load_module())
        except:
            return []

    def __repr__(self):
        return "<module 'apex_C'>"

sys.modules[__name__] = _ApexCModule()