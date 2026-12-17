"""The installed package has to be the package the source describes.

These two run against whatever ``import polyact`` resolves to. In the ordinary
suite that is the editable checkout. In CI's ``package`` job it is the built
wheel in a clean environment, which is the artifact that gets published — so a
wheel missing a file, or carrying a stale version, fails before it ships rather
than after.
"""

from __future__ import annotations

from importlib import metadata, resources

import polyact


def test_the_installed_version_is_the_one_the_package_reports():
    # The version lives in `polyact/__init__.py` and the build reads it from
    # there. If the two ever disagree, the install is stale or the build is
    # reading something else.
    assert metadata.version("polyact") == polyact.__version__


def test_the_typing_marker_ships_with_the_package():
    # The classifiers say `Typing :: Typed`. Without `py.typed` in the installed
    # package a type checker ignores every annotation here, and the claim is
    # false in a way nothing else reports.
    assert resources.files("polyact").joinpath("py.typed").is_file()
