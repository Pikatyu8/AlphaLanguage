import sys
import threading
from typing import Optional

_MB_OK = 0x00000000
_MB_ICONINFORMATION = 0x00000040
_MB_SETFOREGROUND = 0x00010000
_MB_TOPMOST = 0x00040000


def _show_windows_popup(title: str, message: str, sound: bool):
    if sound:
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
    try:
        import ctypes

        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            flags = _MB_OK | _MB_ICONINFORMATION | _MB_SETFOREGROUND | _MB_TOPMOST
            windll.user32.MessageBoxW(0, message, title, flags)
    except Exception:
        # Fallback to terminal bell if GUI popup is unavailable
        print("\a", end="", flush=True)


def notify_ready(
    title: str = "AlphaLanguage",
    message: str = "Ready for command input.",
    sound: bool = True,
    block: bool = False,
) -> Optional[threading.Thread]:
    """Show a persistent popup notification when CLI command input is ready."""
    if sys.platform == "win32":
        if block:
            _show_windows_popup(title, message, sound)
            return None
        t = threading.Thread(
            target=_show_windows_popup,
            args=(title, message, sound),
            daemon=True,
        )
        t.start()
        return t
    print("\a", end="", flush=True)
    return None