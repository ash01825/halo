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
        "operator",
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
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_globals",
        "f_locals",
        "func_code",
        "func_globals",
        "gi_code",
        "gi_frame",
        "os",
        "sys",
        "tb_frame",
        "tb_next",
    }
)
_BLOCKED_CALL_NAMES = frozenset(
    {"__import__", "breakpoint", "compile", "delattr", "eval", "exec", "globals", "input", "locals", "open", "setattr", "vars"}
)

# Executed inside `python -I` in an empty temp dir; CPython sys.addaudithook blocks file writes, host reads,
# subprocesses, sockets, and frame inspection even if AST/builtin guards were somehow reached.
_SANDBOX_DRIVER = r"""
import ast
import builtins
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
    elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
        raise PermissionError(f"Blocked attribute: {{node.attr}}")
    elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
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

compiled = compile(tree, "<audit_python>", "exec")
safe_io = types.ModuleType("io")
safe_io.StringIO = io.StringIO
safe_io.BytesIO = io.BytesIO

safe_builtins = {{k: v for k, v in vars(builtins).items() if k not in BLOCKED_NAMES}}
real_import = builtins.__import__
real_getattr = builtins.getattr

def _safe_getattr(obj, name, *default):
    if isinstance(name, str) and (name in BLOCKED_ATTRS or name.startswith("__")):
        raise PermissionError(f"Blocked getattr: {{name}}")
    return real_getattr(obj, name, *default)

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    global import_depth
    if globals is None or globals.get("__name__") == "__audit_main__":
        top = name.split(".", 1)[0]
        if level != 0 or top not in ALLOWED_MODULES:
            raise ImportError(f"Blocked import: {{name}}")
        if top == "io":
            return safe_io
    import_depth += 1
    try:
        return real_import(name, globals, locals, fromlist, level)
    finally:
        import_depth -= 1

safe_builtins["__import__"] = _guarded_import
safe_builtins["getattr"] = _safe_getattr
exec_globals = {{"__name__": "__audit_main__", "__builtins__": safe_builtins}}

_raw_prefixes = [p for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, getattr(sys, "_stdlib_dir", "")) if p]
ALLOWED_READ_PREFIXES = tuple({{p for base in _raw_prefixes for p in (base, os.path.realpath(base))}})
BLOCKED_AUDIT_EVENTS = frozenset({{
    "ctypes.dlopen", "ctypes.dlsym", "os.exec", "os.posix_spawn", "os.remove", "os.rename",
    "os.rmdir", "os.spawn", "os.system", "os.unlink", "pty.spawn", "shutil.rmtree",
    "socket.__new__", "socket.bind", "socket.connect", "socket.getaddrinfo",
    "subprocess.Popen", "sys._getframe", "webbrowser.open",
}})
in_user_exec = False
import_depth = 0

def _audit_hook(event, args):
    if not in_user_exec or import_depth > 0:
        return
    if event in BLOCKED_AUDIT_EVENTS:
        raise PermissionError(f"Blocked sandbox action: {{event}}")
    if event == "open":
        path = args[0] if args else None
        mode = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
        if any(flag in mode for flag in ("w", "a", "x", "+")) or not isinstance(path, str):
            raise PermissionError("File write/fd open blocked in sandbox")
        if not (path.startswith(ALLOWED_READ_PREFIXES) or "/site-packages/" in path):
            raise PermissionError(f"Host file read blocked: {{path}}")

sys.addaudithook(_audit_hook)
in_user_exec = True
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
            sandbox_py = os.environ.get("HALO_SANDBOX_PYTHON") or sys.executable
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
