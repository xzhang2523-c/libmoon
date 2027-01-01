"""Exercise the version gates in the source tree and installed-wheel harness."""
from importlib.metadata import version

import pytest
from packaging.version import Version

import libmoon
from scripts.check_version import check_progress, check_tag, parse_version
from scripts.verify_bundle import check_metadata


def test_runtime_matches_installation():
    assert libmoon.__version__ == version("libmoon")
    assert str(Version(libmoon.__version__)) == libmoon.__version__


def test_version_progression():
    dev = parse_version('__version__ = "0.3.0.dev1"')
    check_progress(Version("0.2.2"), dev, True)
    check_progress(dev, dev, False)
    check_progress(dev, Version("0.3.0rc1"), True)
    check_progress(Version("0.3.0rc1"), Version("0.3.0"), True)
    for old, new in [(dev, dev), (Version("0.3.0"), dev)]:
        with pytest.raises(ValueError, match="Bump"):
            check_progress(old, new, True)
    with pytest.raises(ValueError):
        parse_version('__version__ = "0.3.0-dev.1"')
    with pytest.raises(ValueError):
        parse_version('__version__ = "0.3.0.dev1"\n__version__ = "0.3.0"')
    for tag in ("v0.3.0.dev1", "v0.3.0-dev.1"):
        check_tag(tag, dev)
    with pytest.raises(ValueError, match="Tag"):
        check_tag("v0.3.0", dev)


def test_archive_metadata_binds_name_and_version():
    metadata = b"Name: libmoon\nVersion: 0.3.0.dev1\n"
    check_metadata(metadata, "0.3.0.dev1")
    with pytest.raises(ValueError, match="version"):
        check_metadata(metadata, "0.2.2")
    with pytest.raises(ValueError, match="version"):
        check_metadata(metadata + b"Version: 0.3.0.dev1\n", "0.3.0.dev1")
    with pytest.raises(ValueError, match="libmoon"):
        check_metadata(b"Name: other\nVersion: 0.3.0.dev1\n", "0.3.0.dev1")
