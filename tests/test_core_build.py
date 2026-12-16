from project_ekv import _core


def test_core_imports():
    assert _core.version() == "0.1.0"
    assert isinstance(_core.has_openmp(), bool)
