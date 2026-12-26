"""Effect plugin package for CARP - Carp Camera Studio.

The app discovers every ``.py`` module in ``engine/effects/`` and
instantiates any class that exposes the contract documented in
:mod:`engine.effects.base` (class ``Effect`` with ``name`` and
``apply(frame, background, person_mask, active, dt, raw_frame=None)``).

Each effect module may contain multiple effect classes; each is loaded as its
own plugin instance.
"""