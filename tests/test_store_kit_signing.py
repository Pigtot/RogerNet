# Verify that release checks distinguish local signatures, identity fields and sandbox permissions.
import runpy
from pathlib import Path

import pytest

kit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/prepare_store_kit.py"))
check = kit["check_slice"]
sandbox = kit["SANDBOX"]
bundle = "org.rogernet.studio"
flags = "CodeDirectory v=20500 size=1 flags=0x10000(runtime)"
team = "T123456789"
adhoc = flags + "\nSignature=adhoc\nTeamIdentifier=not set"
signed = flags + "\nAuthority=Apple Distribution: Test\nTeamIdentifier=" + team


def test_local_verification_does_not_imply_distribution_signing():
    assert check(sandbox, adhoc, bundle) == ("local/ad hoc", None)


def test_team_archive_can_have_a_legacy_app_id_prefix():
    grants = {
        **sandbox,
        "com.apple.developer.team-identifier": team,
        "com.apple.application-identifier": "P123456789." + bundle,
        "com.apple.security.get-task-allow": False,
    }
    assert check(grants, signed, bundle) == ("Apple Distribution: Test", team)


@pytest.mark.parametrize(
    "key,value",
    [
        ("com.apple.application-identifier", "P123456789.org.other.app"),
        ("com.apple.application-identifier", "P123456789.*"),
        ("com.apple.developer.team-identifier", "T999999999"),
        ("com.apple.security.network.client", True),
        ("com.apple.security.get-task-allow", True),
        ("com.apple.security.app-sandbox", False),
    ],
)
def test_other_capabilities_and_mismatches_are_rejected(key, value):
    with pytest.raises(ValueError):
        check({**sandbox, key: value}, signed, bundle)


def test_local_team_mismatch_and_missing_runtime_are_rejected():
    with pytest.raises(ValueError):
        check({**sandbox, "com.apple.developer.team-identifier": team}, adhoc, bundle)
    with pytest.raises(ValueError):
        check(sandbox, adhoc.replace("(runtime)", "(none)"), bundle)
