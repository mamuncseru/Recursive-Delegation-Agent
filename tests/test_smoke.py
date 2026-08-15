import delegator


def test_package_imports():
    assert delegator.__version__
    assert delegator.DEFAULT_MODEL == "claude-opus-5"


def test_anthropic_sdk_available():
    import anthropic

    assert hasattr(anthropic, "Anthropic")
