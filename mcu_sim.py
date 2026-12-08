"""Simulated microcontroller (ESP32) side (tasks 3-7)."""
import math
from protocol import (unpack_command, pack_telemetry,
                      NO_CMD_YET, OK, TIMEOUT)

LOOP_DT_MS = 100          # loop runs every 0.1 s (10 Hz)
TIMEOUT_MS = 500          # stop the wheels after 0.5 s with no new command
COUNTS_PER_REV = 1000     # encoder resolution
WHEEL_RADIUS = 0.1        # m
WHEEL_SEPARATION = 0.6    # m, distance between left and right wheels
MAX_SPEED = 10.0          # rad/s, clamp again on this side for safety


class SimMCU:
    def __init__(self, cmd_link, telem_link):
        self.cmd_link = cmd_link
        self.telem_link = telem_link

        # The microcontroller's own clock. Times are whole milliseconds so
        # timeout comparisons are exact (no floating-point rounding).
        self.time_ms = 0

        self.left_speed = 0.0     # applied wheel speeds, rad/s
        self.right_speed = 0.0
        self.left_angle = 0.0     # total wheel rotation, rad (kept as a float)
        self.right_angle = 0.0

        self.last_seq = -1        # sequence number of the last accepted command
        self.last_cmd_ms = None   # MCU time when the last command arrived
        self.status = NO_CMD_YET
        self.bad_packets = 0

    # ---------- task 3: receive commands ----------
    def read_commands(self):
        """Read every waiting packet and return the newest valid command."""
        newest = None
        while True:
            packet = self.cmd_link.receive()
            if packet is None:
                break
            try:
                seq, t, left, right = unpack_command(packet)
            except ValueError:
                self.bad_packets += 1           # corrupted: throw away
                continue
            if seq <= self.last_seq:            # old or duplicate: ignore
                continue
            self.last_seq = seq
            newest = (left, right)
        return newest

    # ---------- tasks 3 and 7: update speeds, with timeout ----------
    def update_speeds(self):
        command = self.read_commands()
        if command is not None:
            left, right = command
            self.left_speed = max(-MAX_SPEED, min(MAX_SPEED, left))
            self.right_speed = max(-MAX_SPEED, min(MAX_SPEED, right))
            self.last_cmd_ms = self.time_ms
            self.status = OK
        elif (self.last_cmd_ms is not None
              and self.time_ms - self.last_cmd_ms >= TIMEOUT_MS):
            # no command for 0.5 s: fail safe, stop both wheels
            self.left_speed = 0.0
            self.right_speed = 0.0
            self.status = TIMEOUT

    # ---------- task 4: encoders ----------
    def integrate_wheels(self):
        """Wheels turned at the current speeds for the last 0.1 s."""
        dt = LOOP_DT_MS / 1000
        self.left_angle += self.left_speed * dt
        self.right_angle += self.right_speed * dt

    @staticmethod
    def angle_to_counts(angle):
        # Convert the running angle to whole counts only when reporting, so
        # fractions of a count are never lost. floor() makes reverse motion
        # count down the same way forward motion counts up.
        return math.floor(angle / (2 * math.pi) * COUNTS_PER_REV)

    # ---------- task 5: IMU yaw rate ----------
    def yaw_rate(self):
        # differential drive: yaw rate = r (w_right - w_left) / L
        # positive = counterclockwise = turning left
        return WHEEL_RADIUS * (self.right_speed - self.left_speed) / WHEEL_SEPARATION

    # ---------- one 0.1 s loop ----------
    def step(self):
        # 1. Encoders: how far the wheels turned since the last loop,
        #    at the speeds that were applied during that time.
        self.integrate_wheels()

        # 2. Read new commands (or time out) and apply the speeds.
        self.update_speeds()

        # 3-4. Measure yaw rate and send telemetry (task 6).
        self.telem_link.send(pack_telemetry(
            self.time_ms,
            self.last_seq,
            self.angle_to_counts(self.left_angle),
            self.angle_to_counts(self.right_angle),
            self.yaw_rate(),
            self.left_speed,
            self.right_speed,
            self.status,
        ))

        self.time_ms += LOOP_DT_MS
