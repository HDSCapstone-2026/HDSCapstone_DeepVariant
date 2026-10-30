from copy import deepcopy

from federated_variant_calling.deepvariant_federated.server import _is_official_round_zero_seed


def _stage35_config():
    return {
        "experiment": {"id": "wes_deepvariant_fedprox_stage35_v1"},
        "checkpoint": {"initialization_role": "official_deepvariant_1.10.0_wes"},
    }


def _stage35_seed():
    return {
        "source_checkpoint_id": "official_deepvariant_1.10.0_wes_stage35_seed",
        "checkpoint_id": "official_deepvariant_1.10.0_wes_stage35_seed",
        "round_id": 0,
        "eligible_examples": 0,
        "site_id": None,
        "attempt_id": None,
    }


def test_accepts_named_official_stage35_round_zero_seed():
    assert _is_official_round_zero_seed(_stage35_seed(), _stage35_config())


def test_rejects_non_seed_or_nonzero_round_provenance():
    config = _stage35_config()
    seed = _stage35_seed()
    for key, value in (
        ("source_checkpoint_id", "untrusted_model"),
        ("checkpoint_id", "untrusted_model"),
        ("round_id", 1),
        ("eligible_examples", 1),
        ("site_id", "AFR"),
        ("attempt_id", "attempt-1"),
    ):
        altered = deepcopy(seed)
        altered[key] = value
        assert not _is_official_round_zero_seed(altered, config)


def test_stage35_seed_suffix_is_not_accepted_for_other_experiments():
    config = _stage35_config()
    config["experiment"]["id"] = "wes_deepvariant_fedprox_v1"
    assert not _is_official_round_zero_seed(_stage35_seed(), config)
