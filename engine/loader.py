"""Dynamic effect plugin loader."""

from __future__ import annotations

import importlib
import os
import sys
from typing import Dict, List

from app.config import EFFECTS_DIR


class EffectLoader:
    """Loads effect modules from ``effects/`` and instantiates their plugins."""

    def __init__(self, effects_dir: str = EFFECTS_DIR):
        self.effects_dir = effects_dir
        self.classes: Dict[str, type] = {}      # effect name -> class
        self.instances: Dict[str, object] = {}  # effect name -> instance
        if self.effects_dir not in sys.path:
            sys.path.insert(0, effects_dir)

    def reload(self) -> List[str]:
        """Discover and instantiate every Effect subclass in effects/.

        Returns the sorted list of loaded effect names.
        """
        from engine.effects.base import Effect

        self.classes.clear()
        self.instances.clear()
        if not os.path.isdir(self.effects_dir):
            return []
        for fname in sorted(os.listdir(self.effects_dir)):
            if not fname.endswith(".py") or fname in ("__init__.py", "base.py", "effect_base.py"):
                continue
            stem = fname[:-3]
            try:
                # Force a fresh module object so edits to the file are picked up.
                if stem in sys.modules:
                    del sys.modules[stem]
                mod = importlib.import_module(stem)
            except Exception as exc:  # pragma: no cover - report to UI
                print(f"[Ayecam] failed to load {fname}: {exc}", file=sys.stderr)
                continue
            for attr in dir(mod):
                cls = getattr(mod, attr)
                if (
                    isinstance(cls, type)
                    and issubclass(cls, Effect)
                    and cls is not Effect
                    and getattr(cls, "name", None)
                ):
                    self.classes[cls.name] = cls
                    try:
                        self.instances[cls.name] = cls()
                    except Exception as exc:  # pragma: no cover
                        print(f"[Ayecam] failed to instantiate {cls.name}: {exc}",
                              file=sys.stderr)
        return sorted(self.classes.keys())
