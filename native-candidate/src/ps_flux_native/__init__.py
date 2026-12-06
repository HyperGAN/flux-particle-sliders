"""Opt-in native Flux packed training; no native/framework imports here."""


def open_training(config, *, resume=None, **staged):
    """Open the native training profile selected by the session, including archived configs."""
    from particle_sliders.lifecycle import SessionConfig
    from .formulation import BACKEND, HISTORICAL, training_config
    config = SessionConfig.from_dict(training_config(config.as_dict()))
    if config.backend == BACKEND:
        from .anima_v2 import open_training as open_backend
    elif config.backend == HISTORICAL:
        from .lifecycle import open_training as open_backend
    else:
        raise ValueError("Unknown native backend: " + config.backend)
    return open_backend(config, resume=resume, **staged)
