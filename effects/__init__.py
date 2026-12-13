"""Effect plugin package for Ayecam - Webcam Effects Studio.

Host (app.py) discovers every ``.py`` module in the ``effects/`` folder and
instantiates any class that exposes the contract documented in
:mod:`effects.effect_base` (class ``Effect`` with ``name`` and
``apply(frame, background, person_mask, active, dt)``).

Each effect module may contain multiple effect classes; each is loaded as its
own plugin instance.
"""