from bp_tester import HeteroskedasticityTester
from helix import HELIX


def test_legacy_alias_points_to_canonical_helix_class():
    assert HeteroskedasticityTester is HELIX
