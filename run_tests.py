"""Runs each test case, saves a CSV per case, and checks the results (tasks 8-9).

Run:  python3 run_tests.py
CSVs are written to the results/ folder next to this file.
"""
import csv
import math
import os

from protocol import SimLink
from host import CommandSender, TelemetryReceiver
from mcu_sim import (SimMCU, LOOP_DT_MS, COUNTS_PER_REV,
                     WHEEL_RADIUS, WHEEL_SEPARATION)

HOST_DT_MS = 50                         # main computer sends every 0.05 s
MCU_EVERY = LOOP_DT_MS // HOST_DT_MS    # microcontroller runs every 2nd step
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ---------- Test cases ----------
# schedule: (start_s, end_s, left_rad_s, right_rad_s)
# link_down: time windows when the command link is broken. The main computer
#            keeps trying to send, but nothing reaches the microcontroller.
SCENARIOS = {
    "straight":        {"schedule": [(0, 2, 5, 5),   (2, 2.5, 0, 0)]},
    "turn_left":       {"schedule": [(0, 2, 3, 5),   (2, 2.5, 0, 0)]},
    "turn_right":      {"schedule": [(0, 2, 5, 3),   (2, 2.5, 0, 0)]},
    "rotate_in_place": {"schedule": [(0, 2, -3, 3),  (2, 2.5, 0, 0)]},
    "reverse":         {"schedule": [(0, 2, -5, -5), (2, 2.5, 0, 0)]},
    "comm_loss":       {"schedule": [(0, 3, 5, 5)], "link_down": [(1.0, 2.0)]},
}

CSV_COLUMNS = ["host_time_s", "cmd_left", "cmd_right", "link_up",
               "mcu_time_s", "last_seq", "enc_left", "enc_right", "yaw_rate",
               "applied_left", "applied_right", "status"]


def lookup(schedule, t):
    for start, end, left, right in schedule:
        if start <= t < end:
            return left, right
    return None, None


def link_is_down(windows, t):
    return any(start <= t < end for start, end in windows)


# ---------- Run one case ----------
def run_scenario(name, schedule, link_down=()):
    cmd_link, telem_link = SimLink(), SimLink()
    sender = CommandSender(cmd_link)
    receiver = TelemetryReceiver(telem_link)
    mcu = SimMCU(cmd_link, telem_link)

    end_ms = int(round(schedule[-1][1] * 1000))
    rows = []
    step = 0
    while step * HOST_DT_MS < end_ms:
        t = step * HOST_DT_MS / 1000

        # Main computer sends the scheduled command (heartbeat every 0.05 s)
        cmd_link.connected = not link_is_down(link_down, t)
        left, right = lookup(schedule, t)
        if left is not None:
            sender.send(t, left, right)

        # Microcontroller loop every 0.1 s, then main computer reads telemetry
        if step % MCU_EVERY == 0:
            mcu.step()
            for telem in receiver.read_all():
                rows.append({
                    "host_time_s": t,
                    "cmd_left": left,
                    "cmd_right": right,
                    "link_up": cmd_link.connected,
                    **telem,
                })
        step += 1

    save_csv(name, rows)
    return rows


def save_csv(name, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ("yaw_rate", "applied_left", "applied_right"):
                out[key] = f"{row[key]:.6f}"     # trim 32-bit float noise
            writer.writerow(out)
    return path


# ---------- Expected values (worked out by hand) ----------
def expected_counts_per_s(w):
    return w / (2 * math.pi) * COUNTS_PER_REV


def expected_yaw(left, right):
    return WHEEL_RADIUS * (right - left) / WHEEL_SEPARATION


def at(rows, t):
    """The telemetry row at MCU time t."""
    for row in rows:
        if abs(row["mcu_time_s"] - t) < 1e-9:
            return row
    raise KeyError(t)


# ---------- Checks ----------
results = []


def check(case, description, passed, detail=""):
    results.append(passed)
    mark = "PASS" if passed else "FAIL"
    print(f"  [{mark}] {description}" + (f"  ({detail})" if detail else ""))


def check_steady_drive(name, rows, left, right):
    """Between t = 0.5 s and 1.5 s the rover should be in steady motion."""
    t0, t1 = 0.5, 1.5
    for side, w in (("enc_left", left), ("enc_right", right)):
        measured = (at(rows, t1)[side] - at(rows, t0)[side]) / (t1 - t0)
        expected = expected_counts_per_s(w)
        check(name, f"{side} rate = {expected:.1f} counts/s",
              abs(measured - expected) <= 1 / (t1 - t0),   # within 1 count
              f"measured {measured:.1f}")

    yaw_expected = expected_yaw(left, right)
    window = [r for r in rows if t0 <= r["mcu_time_s"] <= t1]
    worst = max(abs(r["yaw_rate"] - yaw_expected) for r in window)
    check(name, f"yaw rate = {yaw_expected:+.4f} rad/s", worst < 1e-4,
          f"max error {worst:.1e}")

    check(name, "status never TIMEOUT while commands are flowing",
          all(r["status"] == "OK" for r in rows))

    final = rows[-1]
    check(name, "wheels stopped after the (0, 0) command",
          final["applied_left"] == 0 and final["applied_right"] == 0)


def check_comm_loss(name, rows):
    # Link goes down at 1.0 s. The last command gets through at 0.95 s and is
    # read on the 1.0 s loop, so the timeout should trip on the 1.5 s loop.
    check(name, "status OK at 1.4 s (still inside the 0.5 s window)",
          at(rows, 1.4)["status"] == "OK", at(rows, 1.4)["status"])
    r = at(rows, 1.5)
    check(name, "TIMEOUT at 1.5 s, both wheels set to 0",
          r["status"] == "TIMEOUT" and r["applied_left"] == 0
          and r["applied_right"] == 0, r["status"])
    check(name, "encoders stop changing during the timeout",
          at(rows, 1.5)["enc_left"] == at(rows, 1.9)["enc_left"]
          and at(rows, 1.5)["enc_right"] == at(rows, 1.9)["enc_right"])
    check(name, "yaw rate 0 during the timeout",
          all(at(rows, t)["yaw_rate"] == 0 for t in (1.5, 1.7, 1.9)))
    r = at(rows, 2.0)
    check(name, "recovers to OK at 5 rad/s when the link returns at 2.0 s",
          r["status"] == "OK" and r["applied_left"] == 5, r["status"])


# ---------- Main ----------
def main():
    for name, scenario in SCENARIOS.items():
        print(f"\n{name}")
        rows = run_scenario(name, scenario["schedule"],
                            scenario.get("link_down", ()))
        if name == "comm_loss":
            check_comm_loss(name, rows)
        else:
            _, _, left, right = scenario["schedule"][0]
            check_steady_drive(name, rows, left, right)

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed. CSVs saved to {RESULTS_DIR}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
