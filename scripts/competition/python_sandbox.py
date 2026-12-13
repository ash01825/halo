"""Isolated subprocess sandbox for deterministic Turn-1 Python verification."""

import logging
import math
import os
import subprocess
import sys
import tempfile
import time

logger = logging.getLogger(__name__)

ALLOWED_MODULES = frozenset(
    {
        "collections",
        "csv",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "io",
        "itertools",
        "json",
        "math",
        "numbers",
        "numpy",
        "pandas",
        "re",
        "scipy",
        "statistics",
        "string",
        "typing",
    }
)

_BLOCKED_ATTRS = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__file__",
        "__getattribute__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__reduce__",
        "__reduce_ex__",
        "__self__",
        "__spec__",
        "__subclasses__",
        "__traceback__",
        "__wrapped__",
        "ag_code",
        "ag_frame",
        "attrgetter",
        "cell_contents",
        "computation",
        "eval",
        "f2py",
        "query",
        "register",
        "singledispatch",
        "singledispatchmethod",
        "stylesheet",
        "to_feather",
        "to_hdf",
        "to_xml",
        "read_html",
        "read_xml",
        "to_orc",
        "to_parquet",
        "to_sql",
        "read_feather",
        "read_hdf",
        "read_orc",
        "read_parquet",
        "read_sql",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_globals",
        "f_locals",
        "ForwardRef",
        "inspect",
        "Formatter",
        "func_code",
        "func_globals",
        "gi_code",
        "gi_frame",
        "get_field",
        "getattr_static",
        "getmembers",
        "get_type_hints",
        "methodcaller",
        "os",
        "sys",
        "tb_frame",
        "tb_next",
        "vformat",
    }
)
_BLOCKED_CALL_NAMES = frozenset(
    {"__import__", "breakpoint", "compile", "delattr", "eval", "exec", "globals", "input", "locals", "open", "setattr", "vars"}
)

# Executed inside `python -I` in an empty temp dir; CPython sys.addaudithook refuses process, network and filesystem
# mutation at every import depth, so it holds even if AST/builtin guards are bypassed. Import depth (kept in a closure)
# only relaxes frame inspection and directory scans that library imports need. This is defense in depth, not OS
# isolation: run untrusted rollouts in a container without network.
_SANDBOX_DRIVER = r"""
import ast
import builtins
import gc
import io
import os
import re
import resource
import string
import sys
import types

ALLOWED_MODULES = {allowed_modules!r}
BLOCKED_ATTRS = {blocked_attrs!r}
BLOCKED_NAMES = {blocked_names!r}
CPU_SEC = {cpu_sec!r}
SAFE_DUNDERS = frozenset({{"__name__", "__qualname__", "__doc__"}})
SAFE_PRIVATE = frozenset({{"_asdict", "_replace", "_fields", "_make"}})

try:
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SEC, CPU_SEC))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (OSError, ValueError):
    pass
if sys.platform.startswith("linux"):
    try:
        mem = 4 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except (OSError, ValueError):
        pass

code = sys.stdin.read()
tree = ast.parse(code, filename="<audit_python>", mode="exec")
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            if top not in ALLOWED_MODULES:
                raise ImportError(f"Blocked import: {{top}}")
    elif isinstance(node, ast.ImportFrom):
        if node.level != 0 or not node.module:
            raise ImportError("Relative imports are blocked")
        top = node.module.split(".", 1)[0]
        if top not in ALLOWED_MODULES:
            raise ImportError(f"Blocked import: {{top}}")
        for alias in node.names:
            if alias.name == "*" or alias.name in BLOCKED_ATTRS or alias.name in BLOCKED_NAMES or alias.name.startswith("__"):
                raise PermissionError(f"Blocked import name: {{alias.name}}")
    elif isinstance(node, ast.Attribute) and (
        node.attr in BLOCKED_ATTRS or (node.attr.startswith("__") and node.attr not in SAFE_DUNDERS)
    ):
        raise PermissionError(f"Blocked attribute: {{node.attr}}")
    elif isinstance(node, ast.MatchClass):
        # Class patterns read attributes by name (keywords, or ``__match_args__``) with the real getattr, outside the
        # attribute guard, and the pattern's class name can be rebound; mapping and sequence patterns stay allowed.
        raise PermissionError("Class patterns are blocked in sandbox")
    elif isinstance(node, ast.Name) and node.id == "__match_args__":
        raise PermissionError("Blocked builtin: __match_args__")
    elif isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or node.id == "__sg__"):
        raise PermissionError(f"Blocked builtin: {{node.id}}")
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("format", "format_map"):
        if node.func.attr == "format_map" or not (isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)):
            raise PermissionError("Dynamic str.format is blocked in sandbox")
        fmt_str = node.func.value.value
        for _, field_name, format_spec, _ in string.Formatter().parse(fmt_str):
            for chunk in (field_name or "", format_spec or ""):
                if "[" in chunk:
                    raise PermissionError("Index traversal inside str.format field is blocked")
                for tok in re.split(r"[^A-Za-z0-9_]+", chunk):
                    if tok and (tok in BLOCKED_ATTRS or tok.startswith("__")):
                        raise PermissionError(f"Blocked attribute inside str.format field: {{tok}}")

# Route every attribute read through __sg__, which checks the name and the object it yields.
class _GuardAttributeLoads(ast.NodeTransformer):

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if not isinstance(node.ctx, ast.Load):
            return node
        return ast.copy_location(
            ast.Call(func=ast.Name(id="__sg__", ctx=ast.Load()), args=[node.value, ast.Constant(node.attr)], keywords=[]),
            node,
        )


tree = ast.fix_missing_locations(_GuardAttributeLoads().visit(tree))
compiled = compile(tree, "<audit_python>", "exec")
safe_io = types.ModuleType("io")
safe_io.StringIO = io.StringIO
safe_io.BytesIO = io.BytesIO

safe_builtins = {{k: v for k, v in vars(builtins).items() if k not in BLOCKED_NAMES}}
real_getattr = builtins.getattr
# Objects whose module is one of these give process, filesystem or interpreter control; no attribute path may yield
# them, nor a module object outside ALLOWED_MODULES (e.g. ``re.enum.bltns``, ``numpy.f2py.subprocess``).
DENIED_OBJECT_MODULES = frozenset({{
    "os", "posix", "nt", "posixpath", "ntpath", "subprocess", "_posixsubprocess", "shutil", "socket", "_socket", "ssl",
    "ctypes", "_ctypes", "sys", "importlib", "_imp", "inspect", "pathlib", "tempfile", "glob", "pty", "signal",
    "multiprocessing", "_multiprocessing", "threading", "_thread", "mmap", "fcntl", "resource", "gc", "code", "codeop",
    "runpy", "pickle", "_pickle", "marshal", "zipimport", "urllib", "http", "ftplib", "smtplib", "webbrowser",
}})
DENIED_OBJECT_IDS = frozenset(
    id(real_getattr(builtins, name))
    for name in ("exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr", "vars", "globals", "locals", "breakpoint", "input")
) | {{id(io.open), id(real_getattr(io, "open_code"))}}

def _guard_value(name, value):
    if isinstance(value, types.ModuleType):
        if value is not safe_io and str(real_getattr(value, "__name__", "")).split(".", 1)[0] not in ALLOWED_MODULES:
            raise PermissionError(f"Blocked module via attribute: {{name}}")
        return value
    if id(value) in DENIED_OBJECT_IDS:
        raise PermissionError(f"Blocked object via attribute: {{name}}")
    try:
        owner = real_getattr(value, "__module__", None)
    except Exception:
        owner = None
    if isinstance(owner, str) and owner.split(".", 1)[0] in DENIED_OBJECT_MODULES:
        raise PermissionError(f"Blocked object via attribute: {{name}} ({{owner}})")
    return value

def _is_user_object(obj):
    owner = obj if isinstance(obj, type) else type(obj)
    return real_getattr(owner, "__module__", None) == "__audit_main__"

def _safe_getattr(obj, name, *default):
    if isinstance(name, str):
        private = name.startswith("_") and name not in SAFE_DUNDERS and name not in SAFE_PRIVATE
        if name in BLOCKED_ATTRS or (private and not (_is_user_object(obj) and not name.startswith("__"))):
            raise PermissionError(f"Blocked getattr: {{name}}")
    return _guard_value(name, real_getattr(obj, name, *default))

import site
import sysconfig
_raw_prefixes = [p for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, getattr(sys, "_stdlib_dir", "")) if p]
_raw_prefixes += [p for p in (*site.getsitepackages(), *sysconfig.get_paths().values()) if p]
ALLOWED_READ_PREFIXES = tuple(
    {{os.path.join(p, "") for base in _raw_prefixes for p in (base, os.path.realpath(base))}}
    | {{"/usr/share/zoneinfo/", "/etc/localtime", "/dev/null", "/dev/urandom"}}
)

def _is_allowed_path(path):
    # normpath folds "..", so "<prefix>/../../etc/hosts" is judged by where it really points.
    return os.path.normpath(os.path.join(os.getcwd(), os.fsdecode(path))).startswith(ALLOWED_READ_PREFIXES)

# Refused at every import depth: a __del__ finalizer can run user code inside a library import.
ALWAYS_BLOCKED_EVENTS = frozenset({{
    "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill", "os.killpg",
    "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.chown",
    "os.chflags", "os.lchflags", "os.symlink", "os.link", "os.utime", "os.setxattr",
    "os.removexattr", "os.chdir", "os.startfile", "pty.spawn", "subprocess.Popen", "shutil.rmtree", "shutil.copyfile",
    "shutil.copytree", "shutil.move", "shutil.chown", "webbrowser.open", "ctypes.call_function", "ctypes.dlsym",
    "ctypes.addressof", "ctypes.string_at", "ctypes.wstring_at", "ctypes.cdata", "ctypes.cdata/buffer",
    "ctypes.set_errno", "ctypes.get_errno", "ctypes.PyObj_FromPtr", "pickle.find_class",
}})
ALWAYS_BLOCKED_PREFIXES = ("socket.", "ftplib.", "smtplib.", "http.client.", "urllib.Request", "sqlite3.", "winreg.")
# Refused at every depth: user code can run inside a library import (finalizers fire when an import drops the last
# reference to a user object), so no event is relaxed by import state. Allowed modules are imported before the hook.
USER_BLOCKED_EVENTS = frozenset({{
    "sys._getframe", "sys._current_frames", "glob.glob", "ctypes.dlopen",
}})
COMPILE_DENIED_ATTRS = frozenset({{
    "f2py", "os", "_os", "posix", "subprocess", "_posixsubprocess", "fork_exec", "mkfifo", "mknod", "system", "popen",
    "spawn", "execv", "execve", "testing", "modules", "builtins", "bltns",
}})
# CPython audits these getters; refusing them keeps every frame (and the driver's globals) out of user reach.
BLOCKED_GETATTR_AUDITS = frozenset({{"tb_frame", "gi_frame", "cr_frame", "ag_frame"}})

def _build_guards(real_import):
    in_compile = False

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if globals is None or globals.get("__name__") == "__audit_main__":
            top = name.split(".", 1)[0]
            if level != 0 or top not in ALLOWED_MODULES:
                raise ImportError(f"Blocked import: {{name}}")
            if top == "io":
                return safe_io
            for item in fromlist or ():
                if item in BLOCKED_ATTRS or item in BLOCKED_NAMES or item.startswith("__"):
                    raise PermissionError(f"Blocked import name: {{item}}")
        module = real_import(name, globals, locals, fromlist, level)
        if globals is None or globals.get("__name__") == "__audit_main__":
            for item in fromlist or ():
                _guard_value(item, real_getattr(module, item, None))
        return module

    def audit_hook(event, args):
        if event in ALWAYS_BLOCKED_EVENTS or event in USER_BLOCKED_EVENTS or event.startswith(ALWAYS_BLOCKED_PREFIXES):
            raise PermissionError(f"Blocked sandbox action: {{event}}")
        if event in ("os.listdir", "os.scandir"):
            path = args[0] if args and isinstance(args[0], (str, bytes)) else "."
            if not _is_allowed_path(path):
                raise PermissionError(f"Host directory scan blocked: {{path}}")
        elif event == "compile" and args and isinstance(args[0], (str, bytes)):
            nonlocal in_compile
            if in_compile:
                return
            # Library code evaluating a user-supplied string (annotations, expressions) bypasses the AST rewrite.
            in_compile = True
            try:
                names = {{n.attr for n in ast.walk(ast.parse(args[0])) if isinstance(n, ast.Attribute)}}
            except (SyntaxError, ValueError, MemoryError, RecursionError):
                names = set()
            finally:
                in_compile = False
            if names & COMPILE_DENIED_ATTRS:
                raise PermissionError(f"Blocked sandbox action: compile of {{sorted(names & COMPILE_DENIED_ATTRS)}}")
        elif event == "object.__getattr__" and len(args) > 1 and args[1] in BLOCKED_GETATTR_AUDITS:
            raise PermissionError(f"Blocked sandbox attribute: {{args[1]}}")
        elif event == "open":
            path = args[0] if args else None
            mode = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            if any(flag in mode for flag in ("w", "a", "x", "+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                raise PermissionError("File write blocked in sandbox")
            if isinstance(path, (str, bytes)) and not _is_allowed_path(path):
                raise PermissionError(f"Host file read blocked: {{path}}")
            if not isinstance(path, (str, bytes)):
                raise PermissionError("File descriptor open blocked in sandbox")

    return guarded_import, audit_hook

import importlib
# Native writers open files in C++, which raises no audit event; pandas treats a None module as not installed.
for _native in (
    "pyarrow", "fastparquet", "tables", "h5py", "sqlalchemy", "pyreadstat", "xlsxwriter", "openpyxl", "lxml", "bs4",
    "html5lib", "odf", "pyxlsb", "xlrd", "zstandard", "lz4", "brotli", "snappy",
):
    sys.modules[_native] = None
for _node in ast.walk(tree):
    _names = []
    if isinstance(_node, ast.Import):
        _names = [a.name for a in _node.names]
    elif isinstance(_node, ast.ImportFrom) and _node.module:
        _names = [_node.module] + [f"{{_node.module}}.{{a.name}}" for a in _node.names]
    for _name in _names:
        try:
            importlib.import_module(_name)
            if _name == "scipy" or _name.startswith("scipy."):
                importlib.import_module("scipy.stats")
        except Exception:
            pass
safe_builtins["__import__"], _hook = _build_guards(builtins.__import__)
safe_builtins["getattr"] = _safe_getattr
safe_builtins["__sg__"] = _safe_getattr
exec_globals = {{"__name__": "__audit_main__", "__builtins__": safe_builtins}}
sys.addaudithook(_hook)
del _hook, _build_guards
# Cyclic GC would run user __del__ finalizers inside library imports, where the audit hook is relaxed.
gc.disable()
exec(compiled, exec_globals)
"""


def run_python_sandbox(
    code: str,
    timeout_sec: float = 5.0,
    max_output_bytes: int = 16384,
) -> dict[str, object]:
    """Execute Turn-1 verification Python in an isolated, network/fs-restricted subprocess."""
    if not code or not code.strip():
        return {
            "stdout": "",
            "stderr": "Empty Python code",
            "exit_code": 1,
            "timed_out": False,
            "elapsed_ms": 0.0,
        }

    driver = _SANDBOX_DRIVER.format(
        allowed_modules=set(ALLOWED_MODULES),
        blocked_attrs=set(_BLOCKED_ATTRS),
        blocked_names=set(_BLOCKED_CALL_NAMES),
        cpu_sec=math.ceil(timeout_sec + 1.0),
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="halo_py_") as tmpdir:
        clean_env = {
            "PATH": "",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "MALLOC_ARENA_MAX": "2",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        try:
            sandbox_py = os.environ.get("AUDIT_SANDBOX_PYTHON") or sys.executable
            proc = subprocess.run(
                [sandbox_py, "-I", "-c", driver],
                input=code.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                env=clean_env,
                timeout=timeout_sec,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "stdout": proc.stdout[:max_output_bytes].decode("utf-8", errors="replace"),
                "stderr": proc.stderr[:max_output_bytes].decode("utf-8", errors="replace"),
                "exit_code": proc.returncode,
                "timed_out": False,
                "elapsed_ms": round(elapsed_ms, 2),
            }
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stdout_raw = exc.stdout[:max_output_bytes] if exc.stdout else b""
            stderr_raw = exc.stderr[:max_output_bytes] if exc.stderr else b""
            return {
                "stdout": stdout_raw.decode("utf-8", errors="replace"),
                "stderr": (stderr_raw.decode("utf-8", errors="replace") + "\nTimeoutExpired").strip(),
                "exit_code": -1,
                "timed_out": True,
                "elapsed_ms": round(elapsed_ms, 2),
            }
        except OSError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Sandbox launch failure: %s", exc)
            return {
                "stdout": "",
                "stderr": str(exc),
                "exit_code": 1,
                "timed_out": False,
                "elapsed_ms": round(elapsed_ms, 2),
            }
