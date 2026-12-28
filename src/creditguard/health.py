from creditguard import __version__


def get_health_status() -> dict[str, str]:
    """Return a local package health response; this is not a network API."""
    return {
        "service": "creditguard",
        "status": "ok",
        "version": __version__,
    }
