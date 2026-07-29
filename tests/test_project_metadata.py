import sys

import kvbuffer


def test_package_imports_on_python_312_or_newer():
    assert sys.version_info >= (3, 12)
    assert kvbuffer.__version__ == "0.1.0"
