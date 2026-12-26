# Ayecam Project Structure

```text
Ayecam/
├── app/                      # Wiring & config
│   ├── main.py               # Entrypoint / integrator (was app_qt.py)
│   └── config.py             # Paths, model names, constants
│
├── pipeline/                 # [A] Camera, MediaPipe & vcam
│   ├── worker.py             # Capture loop, processing, vcam, FPS
│   └── platform.py           # Device discovery, OS quirks
│
├── ui/                       # [B] Qt UI, settings & HTTP API
│   ├── window.py             # Main window state & composition
│   ├── tabs.py               # Tab builders (TabsMixin)
│   ├── handlers.py           # UI actions (HandlersMixin)
│   ├── themes.py             # Themes & QSS
│   ├── settings_store.py     # Load/save & helpers
│   └── api_server.py         # Local HTTP API / viewer
│
├── engine/                   # [C] Gestures, drawing & effects
│   ├── air_draw.py           # Pure air-draw/erase logic
│   ├── gestures.py           # Detection, bindings, gates
│   ├── loader.py             # Effect plugin loader
│   └── effects/              # Drop-in effect plugins
│       ├── __init__.py
│       ├── base.py
│       ├── ascii_effect.py
│       ├── disappear.py
│       ├── face_overlay.py
│       ├── face_pixelate.py
│       ├── full_overlay.py
│       ├── glitch_effect.py
│       ├── goku_teleport.py
│       ├── text_overlay.py
│       ├── transform_png.py
│       └── watchdog_ayelinn.py
│
├── config/                   # Tracked defaults / presets
│   ├── gestures.json
│   └── sounds.json
│
├── packaging/                # Build & release artifacts
│   └── Ayecam.spec
│
├── docs/                     # Guides (keep README.md at root)
│   ├── SETUP.md
│   └── RELEASE.md
│
├── README.md
├── requirements.txt
└── .gitignore                # Ignores settings.json (local/runtime)
```

## Ownership

- **A — Pipeline/camera:** `pipeline/worker.py`, `pipeline/platform.py`
- **B — UI/settings:** `ui/window.py`, `ui/tabs.py`, `ui/handlers.py`, `ui/themes.py`, `ui/settings_store.py`, `ui/api_server.py`
- **C — Effects/gestures:** `engine/air_draw.py`, `engine/gestures.py`, `engine/loader.py`, `engine/effects/*`
- **Shared/integrator:** `app/main.py`, `app/config.py`, build/docs files

## Rules

- Keep `app/main.py` as the thin composition/entrypoint only.
- New effect = new file in `engine/effects/` + register it; avoid touching unrelated files.
- Feature logic should be pure functions where practical (e.g. `air_draw.update/render`).
- Agree on shared `state` keys and function signatures before cross-team changes.
- Work on separate branches/worktrees and merge small PRs often.
