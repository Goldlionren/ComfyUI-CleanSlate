\
import gc, traceback, os, sys, time
try:
    import torch
except Exception:
    torch = None

try:
    from comfy import model_management as mm
except Exception:
    mm = None

def _close_managers(mgr):
    for attr in ("close", "shutdown", "stop", "dispose", "finalize"):
        m = getattr(mgr, attr, None)
        if callable(m):
            try:
                m()
            except Exception:
                pass

def _trim_os_memory():
    try:
        if sys.platform.startswith("linux"):
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim(0)
        elif os.name == "nt":
            import ctypes, ctypes.wintypes as wt
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            GetCurrentProcess = kernel32.GetCurrentProcess
            GetCurrentProcess.restype = wt.HANDLE
            SetProcessWorkingSetSize = kernel32.SetProcessWorkingSetSize
            SetProcessWorkingSetSize.argtypes = [wt.HANDLE, wt.SIZE_T, wt.SIZE_T]
            h = GetCurrentProcess()
            SetProcessWorkingSetSize(h, ctypes.c_size_t(-1 & 0xFFFFFFFFFFFFFFFF), ctypes.c_size_t(-1 & 0xFFFFFFFFFFFFFFFF))
    except Exception:
        pass

def _cuda_ipc_collect():
    if torch and hasattr(torch, "cuda") and torch.cuda.is_available():
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass

class CleanSlateCleanup:
    CATEGORY = "utils"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "samples": ("LATENT",),
            },
            "optional": {
                "offload_managers": ("*", {"forceInput": True, "default": None}),
                "ultra_mode": ("BOOLEAN", {"default": True}),
                "aggressive_gc": ("BOOLEAN", {"default": True}),
                "clear_cuda": ("BOOLEAN", {"default": True}),
                "clear_xpu": ("BOOLEAN", {"default": True}),
                "free_cpu_ram": ("BOOLEAN", {"default": True}),
            },
        }

    @staticmethod
    def _empty_cuda_all_devices():
        if torch and hasattr(torch, "cuda") and torch.cuda.is_available():
            try:
                for i in range(torch.cuda.device_count()):
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass

    @staticmethod
    def _empty_xpu():
        if torch and hasattr(torch, "xpu"):
            try:
                torch.xpu.empty_cache()
                sync = getattr(torch.xpu, "synchronize", None)
                if callable(sync):
                    sync()
            except Exception:
                pass

    @staticmethod
    def _unload(granular=True, also_vae=False):
        if mm is None:
            return
        if granular:
            names = ["unload_unet","unload_clip","unload_controlnet","unload_lora"]
            if also_vae:
                names.append("unload_vae")
            for name in names:
                fn = getattr(mm, name, None)
                if callable(fn):
                    try: fn()
                    except Exception: pass

        # soft clear
        fn_soft = getattr(mm, "soft_empty_cache", None)
        if callable(fn_soft):
            try: fn_soft()
            except Exception: pass

        # full clear fallback
        fn_all = getattr(mm, "unload_all_models", None)
        if callable(fn_all):
            try: fn_all()
            except Exception: pass

        if callable(fn_soft):
            try: fn_soft()
            except Exception: pass

    def _sweep(self, clear_cuda, clear_xpu, free_cpu_ram):
        if self.aggressive_gc:
            try: gc.collect()
            except Exception: pass

        if clear_cuda:
            self._empty_cuda_all_devices()
            _cuda_ipc_collect()
        if clear_xpu:
            self._empty_xpu()

        if free_cpu_ram:
            _trim_os_memory()

    def run(self, samples, offload_managers=None, ultra_mode=True, aggressive_gc=True, clear_cuda=True, clear_xpu=True, free_cpu_ram=True):
        self.aggressive_gc = aggressive_gc

        # 0) close external managers
        if offload_managers is not None:
            try:
                if isinstance(offload_managers, (list, tuple)):
                    for m in offload_managers: _close_managers(m)
                else:
                    _close_managers(offload_managers)
            except Exception: pass

        # 1) unload models (ultra_mode -> also unload VAE)
        try:
            self._unload(granular=True, also_vae=ultra_mode)
        except Exception:
            traceback.print_exc(limit=1)

        # 2) multi-pass sweep: repeat a few times to let allocator coalesce
        for _ in range(3 if ultra_mode else 1):
            self._sweep(clear_cuda, clear_xpu, free_cpu_ram)
            time.sleep(0.02)

        return (samples,)
