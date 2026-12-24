# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

block_cipher = None
root = Path(globals().get('SPECPATH', Path.cwd())).resolve()

datas = []
# Bundled assets/models required at runtime
for name in ['hand_landmarker.task', 'selfie_segmenter.tflite', 'face_detector.tflite']:
    p = root / name
    if p.exists():
        datas.append((str(p), '.'))
for folder in ['effects', 'icons', 'Pics', 'sounds']:
    p = root / folder
    if p.exists():
        datas.append((str(p), folder))

# mediapipe ships native binaries / data that PyInstaller may miss
binaries = []
hiddenimports = [
    'app_config',
    'gestures',
    'effects_loader',
    'api_server',
    'ui_themes',
    'platform_layer',
    'effect_base',
    'effects',
    'effects.effect_base',
    'effects.text_overlay',
    'effects.transform_png',
    'effects.disappear',
    'effects.glitch_effect',
    'effects.face_pixelate',
    'effects.face_overlay',
    'effects.full_overlay',
    'effects.goku_teleport',
    'effects.ascii_effect',
    'winsound',
]
try:
    from PyInstaller.utils.hooks import collect_all
    _m_datas, _m_bins, _m_hidden = collect_all('mediapipe')
    datas += _m_datas
    binaries += _m_bins
    hiddenimports += _m_hidden
except Exception:
    try:
        from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
        datas += collect_data_files('mediapipe')
        binaries += collect_dynamic_libs('mediapipe')
    except Exception:
        pass

a = Analysis(
    ['app_qt.py'],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Ayecam',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(root / 'Pics' / 'ayecamicon.ico') if (root / 'Pics' / 'ayecamicon.ico').exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Ayecam',
)
