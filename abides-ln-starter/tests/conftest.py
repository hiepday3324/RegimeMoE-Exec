import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--abides-repo",
        default=None,
        help="enable real-kernel fixture tests using this source directory",
    )


@pytest.fixture
def abides_repo(request):
    root = request.config.getoption("--abides-repo")
    if root is None:
        pytest.skip("real ABIDES source not supplied; use --abides-repo")
    return root
