"""Assert a CUDA worker initialized without cuBLAS policy is rejected."""

from rico.domain.control_programs import configure_cuda_determinism
from tests._initialize_cuda import CUDA_INITIALIZED


def main() -> None:
    """Check that late deterministic configuration fails closed."""
    assert CUDA_INITIALIZED
    try:
        configure_cuda_determinism(7)
    except RuntimeError as error:
        message = str(error)
        assert (
            "before CUDA initialization" in message or "CUDA was initialized" in message
        )
        return
    raise AssertionError("unsafe reused CUDA worker was accepted")


if __name__ == "__main__":
    main()
