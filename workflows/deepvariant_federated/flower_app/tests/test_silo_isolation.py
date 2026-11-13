from federated_variant_calling.schemas import ContractError, path_is_within, require_within


def test_symlink_escape_is_not_allowed(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    link = allowed / "escape"
    link.symlink_to(outside, target_is_directory=True)
    assert not path_is_within(link / "file", allowed)
    try:
        require_within(str(link / "file"), str(allowed), "input")
    except ContractError:
        pass
    else:
        raise AssertionError("symlink escape was accepted")

