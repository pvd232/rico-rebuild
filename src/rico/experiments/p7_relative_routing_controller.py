"""Use the repaired guarded supervisor for the unique relative-routing packet."""

from experiments.p7_benchmark import controller
from rico.experiments.p7_relative_routing_score import DATA, publish, read_packet


def main() -> None:
    """Retain worker on unknown errors; provider scheduling owns the hard cutoff."""
    controller.DATA = DATA
    controller.read_packet = read_packet
    controller.publish = publish
    controller.main()


if __name__ == "__main__":
    main()
