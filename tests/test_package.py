"""Basic smoke tests for package installation and imports."""

import enterprise_ai_support_agent
from enterprise_ai_support_agent import rag


def test_package_imports() -> None:
    assert enterprise_ai_support_agent.__version__ == "0.1.0"
    assert rag is not None
