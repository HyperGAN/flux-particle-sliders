"""Select an architecture for a new config without importing native dependencies."""
PROFILE = "particle-joint2-r16-v1"  # fresh default: the joint2 winner
CYCLE28_PROFILE = "anima-2b-v2"
JOINT2_BACKEND = "flux_native_packed_joint2"
CYCLE28_BACKEND = "flux_native_packed_anima_v2"
BACKEND = JOINT2_BACKEND
HISTORICAL = "flux_native_packed"


def training_config(raw, *, resuming=False):
    if raw["backend"] != HISTORICAL:
        return raw
    if "pg_version" not in raw["options"] and "initialization_policy" not in raw["options"]:
        return dict(raw, backend=BACKEND)
    if not resuming:
        raise ValueError("Start with the built-in recipe or resume an archived training checkpoint")
    return raw
