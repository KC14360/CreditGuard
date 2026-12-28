from creditguard.health import get_health_status


def main() -> None:
    status = get_health_status()
    print(f"{status['service']}: {status['status']} (version {status['version']})")
    print("Milestone 1 scaffold is ready. No model has been trained yet.")


if __name__ == "__main__":
    main()
