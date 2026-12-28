import platform
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    if sys.version_info < (3, 11) or sys.version_info >= (3, 13):
        raise SystemExit("Use Python 3.11 or 3.12 for this project.")
    print("Environment version check: OK")


if __name__ == "__main__":
    main()
