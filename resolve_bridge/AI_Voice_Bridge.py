# DaVinci Resolve Workspace -> Scripts -> Utility -> AI_Voice_Bridge
import os
import runpy
import traceback

_install_dir = os.path.join(os.environ.get("LOCALAPPDATA", ""), "AI_Voice_Bridge")
_target = os.path.join(_install_dir, "resolve_ui.py")
_err_log = os.path.join(_install_dir, "last_error.log")

try:
    if not os.path.isfile(_target):
        raise FileNotFoundError("AI_Voice_Bridge client not found: " + _target)
    _mod = runpy.run_path(_target, run_name="ai_voice_bridge_menu")
    _mod["launch_ui"](
        resolve_obj=globals().get("resolve"),
        fusion_obj=globals().get("fusion"),
        bmd_obj=globals().get("bmd"),
    )
except Exception:
    tb = traceback.format_exc()
    print("[AI_Voice_Bridge ERROR]\n" + tb)
    try:
        os.makedirs(_install_dir, exist_ok=True)
        with open(_err_log, "w", encoding="utf-8") as _f:
            _f.write(tb)
    except Exception:
        pass
