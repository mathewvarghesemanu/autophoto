"""autophoto: unattended local RAW development (Phase 1)."""

__version__ = "0.4.1"


def main() -> int:
    from .cli import main as _main
    return _main()
