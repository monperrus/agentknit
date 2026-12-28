"""The tests' own sessions stay out of the developer's transcript store."""

from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path

import pytest

import agentknit


@pytest.mark.skipif(sys.platform == "win32", reason="no pwd database")
def test_the_store_is_not_in_the_real_home() -> None:
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert not agentknit.LOG_BASE.is_relative_to(real_home / ".local")
    assert agentknit.LOG_BASE == agentknit._core.LOG_BASE
