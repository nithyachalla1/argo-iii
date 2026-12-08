"""Message formats and the simulated link, shared by both sides.

Both the main computer (Jetson) and the microcontroller (ESP32) must follow
these formats exactly, byte for byte.
"""
import struct
import queue

# ---------- Command: main computer -> microcontroller ----------
CMD_HEADER = 0xAA
# header, seq, time_ms, left_speed, right_speed   (17 bytes + 1 checksum = 18)
CMD_FORMAT = '<BIIff'

# ---------- Telemetry: microcontroller -> main computer ----------
TELEM_HEADER = 0xBB
# header, mcu_time_ms, last_seq, enc_left, enc_right, yaw_rate,
# applied_left, applied_right, status            (30 bytes + 1 checksum = 31)
# last_seq and encoder counts are signed ('i'): last_seq starts at -1 and
# encoder counts go negative when a wheel turns backwards.
TELEM_FORMAT = '<BIiiifffB'

# status codes sent as one byte
NO_CMD_YET = 0
OK = 1
TIMEOUT = 2
STATUS_NAMES = {NO_CMD_YET: "NO_CMD_YET", OK: "OK", TIMEOUT: "TIMEOUT"}


def checksum(data):
    """Add up every byte, keep the remainder after dividing by 256."""
    return sum(data) % 256


def _finish(body):
    return body + bytes([checksum(body)])


def _check(packet, fmt, header):
    """Verify checksum and header, return the unpacked fields after the header."""
    if len(packet) != struct.calcsize(fmt) + 1:
        raise ValueError("wrong length")
    body, check = packet[:-1], packet[-1]
    if checksum(body) != check:
        raise ValueError("bad checksum")
    fields = struct.unpack(fmt, body)
    if fields[0] != header:
        raise ValueError("wrong header")
    return fields[1:]


# ---------- Commands ----------
def pack_command(seq, t, left, right):
    time_ms = int(round(t * 1000))
    return _finish(struct.pack(CMD_FORMAT, CMD_HEADER, seq, time_ms, left, right))


def unpack_command(packet):
    seq, time_ms, left, right = _check(packet, CMD_FORMAT, CMD_HEADER)
    return seq, time_ms / 1000, left, right


# ---------- Telemetry ----------
def pack_telemetry(time_ms, last_seq, enc_left, enc_right, yaw_rate,
                   applied_left, applied_right, status):
    return _finish(struct.pack(TELEM_FORMAT, TELEM_HEADER, time_ms, last_seq,
                               enc_left, enc_right, yaw_rate,
                               applied_left, applied_right, status))


def unpack_telemetry(packet):
    (time_ms, last_seq, enc_left, enc_right, yaw_rate,
     applied_left, applied_right, status) = _check(packet, TELEM_FORMAT, TELEM_HEADER)
    return {
        "mcu_time_s": time_ms / 1000,
        "last_seq": last_seq,
        "enc_left": enc_left,
        "enc_right": enc_right,
        "yaw_rate": yaw_rate,
        "applied_left": applied_left,
        "applied_right": applied_right,
        "status": STATUS_NAMES.get(status, f"UNKNOWN({status})"),
    }


# ---------- Simulated one-way link ----------
class SimLink:
    """Stands in for one direction of the serial cable.

    On the real rover, replace this with a class that has the same send() and
    receive() methods but uses pyserial.
    """

    def __init__(self):
        self.q = queue.Queue()
        self.connected = True      # set False to simulate a broken link

    def send(self, data):
        if self.connected:         # a broken link silently loses packets
            self.q.put(data)

    def receive(self):
        if self.q.empty():
            return None            # never wait: control loops must keep running
        return self.q.get()
