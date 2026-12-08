"""Main computer (Jetson) side: sends wheel commands, receives telemetry."""
from protocol import pack_command, unpack_telemetry

MAX_SPEED = 10.0    # rad/s, safety limit applied before sending
HOST_DT = 0.05      # send a command every 0.05 s (20 Hz)


class CommandSender:
    """Numbers, limits, packs and sends wheel-speed commands (task 2)."""

    def __init__(self, link):
        self.link = link
        self.seq = 0

    def send(self, t, left, right):
        left = max(-MAX_SPEED, min(MAX_SPEED, left))
        right = max(-MAX_SPEED, min(MAX_SPEED, right))
        self.link.send(pack_command(self.seq, t, left, right))
        self.seq += 1


class TelemetryReceiver:
    """Reads every telemetry packet waiting on the link (task 6)."""

    def __init__(self, link):
        self.link = link
        self.bad_packets = 0

    def read_all(self):
        messages = []
        while True:
            packet = self.link.receive()
            if packet is None:
                break
            try:
                messages.append(unpack_telemetry(packet))
            except ValueError:
                self.bad_packets += 1
        return messages
