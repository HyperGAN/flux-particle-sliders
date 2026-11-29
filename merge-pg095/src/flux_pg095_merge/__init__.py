"""Merge native RAW files from FLUX.1 Schnell's original PG 0.9.5 training cohort."""
from importlib.metadata import version
from inspect import getsourcefile
from pathlib import Path
from hashlib import sha256

from particle_slider_merging.image_projections import native_image_provider


def _cohort(packet):
    from ps_flux_native95 import adapter, native
    from ps_flux_native95.contracts import (
        CORE_REVISION,
        INITIALIZATION_POLICY,
        MODEL,
        MODEL_REVISION,
        PROTOCOL,
        SOURCE_PROFILE,
        WEIGHT_POLICY,
    )
    from ps_flux_native95.initialization import validate_receipt
    from ps_flux_native95.lifecycle import NATIVE_BACKEND

    spec = packet["specification"]
    config = dict(spec["configuration"])
    recorded_sources = spec["identity"]["sources"]
    for module in (adapter, native):
        digest = sha256(Path(getsourcefile(module)).read_bytes()).hexdigest()
        if recorded_sources.get(module.__name__) != digest:
            raise ValueError("The native adapter or runtime source differs from the RAW packet")
    model = spec["identity"]["model"]
    factory = NATIVE_BACKEND._sources()
    if (
        version("particlegan") != "0.9.5"
        or version("particle-sliders-core") != "0.14.1"
        or CORE_REVISION != "41f6066f2d2644902670d5eb736de052e1a70553"
        or factory.get("prepare") != "45361103c5d9e777fca3e76ac24a3b11e03172dd8343efd22f1820d10997061e"
        or spec["factory_sources"] != factory
        or spec["identity"]["protocol"] != PROTOCOL
        or (model.get("model"), model.get("revision")) != (MODEL, MODEL_REVISION)
        or config.get("source_profile") != SOURCE_PROFILE
        or config.get("weight_policy") != WEIGHT_POLICY
        or config.get("initialization_policy") != INITIALIZATION_POLICY
    ):
        raise ValueError("This merge requires the original FLUX.1 Schnell PG 0.9.5 model and factory")

    # Each source retains its training lineage in its leaf packet. The frozen
    # base, branch schema, graph, protocol and factory must agree across leaves.
    receipt = config.pop("initialization")
    validate_receipt(receipt, cohort=receipt["cohort_id"])
    return dict(spec, configuration=config)


merge = native_image_provider("flux-1-schnell-pg095", ("flux_native_packed95",), "flux", identity=_cohort)
