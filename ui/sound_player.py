"""Play and stop soundboard files."""

import threading

from pipeline import platform as platform_layer




_sound_procs = []
_sound_lock = threading.Lock()


def _prune_sound_procs():
    with _sound_lock:
        _sound_procs[:] = [p for p in _sound_procs if p.poll() is None]


def _play_sound_file(path: str) -> bool:
    """Play *path* in a fresh player process.

    Every call spawns a new process — deliberately no reuse/debounce — so
    rapid clicks on a soundboard button re-trigger playback immediately
    even while a previous instance is still playing.
    """
    def _register(proc):
        with _sound_lock:
            _sound_procs.append(proc)
        _prune_sound_procs()

    return platform_layer.play_sound_file(path, _register)


def _stop_all_sounds():
    with _sound_lock:
        procs = list(_sound_procs)
        _sound_procs.clear()
    for proc in procs:
        try:
            proc.terminate()
        except Exception:
            pass
