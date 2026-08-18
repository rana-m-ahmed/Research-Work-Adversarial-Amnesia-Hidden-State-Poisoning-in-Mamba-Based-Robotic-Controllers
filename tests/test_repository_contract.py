from hispa.cli.validate_repository import main


def test_repository_validator_passes():
    assert main() == 0
