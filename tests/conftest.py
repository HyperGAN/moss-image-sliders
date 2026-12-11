from importlib.metadata import PackageNotFoundError, version

import pytest


def pytest_collection_modifyitems(items):
    try:
        archived = (version("particle-sliders-core"), version("particlegan")) == ("0.15.1", "0.11.0")
    except PackageNotFoundError:
        archived = False
    if not archived:
        marker = pytest.mark.skip(reason="requires the isolated HNDL profile")
        for item in items:
            if item.get_closest_marker("hndl_archive"):
                item.add_marker(marker)
