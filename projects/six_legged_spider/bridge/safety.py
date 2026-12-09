"""One stop path, and what happens when the process itself dies.

Ctrl-C, Ctrl-\\ (SIGQUIT), Ctrl-Z (SIGTSTP: a frozen process would leave the pulses running,
so here it stops instead), SIGTERM, SIGHUP (a dropped SSH connection), any exception, the
overrun limit, the hold limit and the run cap all end in ``SafetyStop.stop``: on every board,
signal lines low, one PWM period, then the chip to sleep, each step tried even if the one
before failed.

WHAT SOFTWARE CANNOT DO. The PCA9685 keeps sending its last pulses with no help from the
Pi. If the Pi crashes, hangs in the kernel, loses power or browns out, the servos keep
holding the last pose under full torque, and no line of Python can change that. A hand on
a physical power cut is the only stop that always works. The power board's switch is NOT
one: by ``hardware.dox`` it needs a press, three blinks and a release in a window, seconds
in all. So: the battery plug or an inline switch within reach, at every motion.

What helps, as far as was checked (none of it on hardware):
- The guard (below): a second process that takes over if the walking process dies or
  hangs, from the first pulse of `run` on. It covers a Python crash, a kill and a loop stuck in
  user space. It does not cover the Pi dying, because it is on the Pi. Only `run` has it:
  `stand`, `sine`, `scale` and `identify` end through the signals above, and a kill -9 of one
  of them leaves its last pulses running.
- The Pi's hardware watchdog (``/dev/watchdog``) is NOT used. It resets the SoC after at
  most about 15 s (assumption), and a reboot does not reset the PCA9685, which is powered
  from the board (assumption), so the pulses go on through the boot, and the lab loses the
  machine for a minute. It would only help together with a service that stops the chip at
  boot, on an image we do not own.

The behaviour of the real servos on a low line is (assumption) until the lab sees it.

Runs on the Pi: standard library only, plus ``bridge.hardware`` in the guard's main.
"""

from __future__ import annotations

import argparse
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

STOP_SIGNALS = {signal.SIGINT: "ctrl_c", signal.SIGTERM: "sigterm", signal.SIGHUP: "sighup",
                signal.SIGQUIT: "sigquit", signal.SIGTSTP: "sigtstp"}


class StopRequested(Exception):  # noqa: N818 - a request, not an error
    """A stop signal arrived."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LoopFault(Exception):
    """The loop itself asks for a stop: overrun limit, IMU gone, large tilt, low battery."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


@dataclass
class StopReport:
    reason: str
    detail: str = ""
    failures: list[str] = field(default_factory=list)

    @property
    def outputs_off(self) -> bool:
        return not self.failures


def safe_print(text: str) -> None:
    """A dropped SSH connection must not raise out of the stop path."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


class SafetyStop:
    """The stop path. Idempotent: the first report stands, unless it failed, when another
    call tries again. It cannot be interrupted by a further stop signal."""

    def __init__(self, stop_outputs: Callable[[], list[str]]) -> None:
        self._stop_outputs = stop_outputs
        self.report: StopReport | None = None

    def stop(self, reason: str, detail: str = "") -> StopReport:
        if self.report is not None and self.report.outputs_off:
            return self.report
        previous = {}
        try:
            for number in STOP_SIGNALS:
                previous[number] = signal.signal(number, signal.SIG_IGN)
        except ValueError:  # not the main thread: nothing to protect against
            previous = {}
        try:
            try:
                failures = self._stop_outputs()
            except Exception as error:  # noqa: BLE001 - this is the last line of defence
                failures = [f"stop raised {error!r}"]
            self.report = StopReport(reason, detail, failures)
            if failures:
                safe_print("*" * 72)
                safe_print("STOP FAILED: THE SERVOS MAY STILL BE DRIVEN. CUT THE POWER NOW.")
                for failure in failures:
                    safe_print(f"  {failure}")
                safe_print("*" * 72)
            return self.report
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)


@contextmanager
def stop_signals() -> Iterator[None]:
    """Turn the stop signals into one ``StopRequested``. A second one does nothing, so it
    cannot land inside the stop path. Main thread only."""
    fired = [False]

    def handler(number: int, frame: object) -> None:  # noqa: ARG001
        if not fired[0]:
            fired[0] = True
            raise StopRequested(STOP_SIGNALS[signal.Signals(number)])

    previous = {number: signal.signal(number, handler) for number in STOP_SIGNALS}
    try:
        yield
    finally:
        for number, old in previous.items():
            signal.signal(number, old)


# --- the guard ---------------------------------------------------------------- #
HEARTBEAT = b"h"
QUIT = b"q"
PAUSE = b"p"
READY = b"ready\n"
GUARD_TIMEOUT_S = 1.0
GUARD_STOP_ATTEMPTS = 3  # a bus that hung the walking process may come back
GUARD_STOP_PAUSE_S = 0.5
EXIT_STOP_FAILED = 3


def guard_loop(
    fd: int, stop: Callable[[], list[str]], kill_parent: Callable[[], None],
    timeout_s: float = GUARD_TIMEOUT_S, monotonic: Callable[[], float] = time.monotonic,
) -> str:
    """Watch the walking process through a pipe. EOF: it died. Silence after a heartbeat,
    for ``timeout_s``: it hangs, so it is killed first. Either way the chips stop. ``q``
    = it finished and stopped them itself. ``p`` = a pause without heartbeats (waiting
    for go). Returns what happened."""
    armed_at: float | None = None
    while True:
        wait = 0.1 if armed_at is not None else None
        ready, _, _ = select.select([fd], [], [], wait)
        if ready:
            data = os.read(fd, 256)
            if not data:
                stop()
                return "parent_died"
            if QUIT in data:
                return "quit"
            if data.rstrip(HEARTBEAT).endswith(PAUSE):
                armed_at = None
            elif HEARTBEAT in data:
                armed_at = monotonic()
        elif armed_at is not None and monotonic() - armed_at > timeout_s:
            kill_parent()
            stop()
            return "parent_hung"


class GuardClient:
    """The walking process's end of the guard. ``start`` returns once the guard runs."""

    def __init__(self, robot_file: Path | None, *, fake_record: Path | None = None) -> None:
        # The guard runs from the project root, whatever the caller's folder is.
        self.robot_file = None if robot_file is None else Path(robot_file).resolve()
        self.fake_record = None if fake_record is None else Path(fake_record).resolve()
        self.process: subprocess.Popen | None = None

    def start(self, wait_s: float = 15.0) -> None:
        """Raises ``RuntimeError`` if the guard does not come up."""
        command = [sys.executable, "-m", "bridge.safety", "--parent", str(os.getpid())]
        if self.robot_file is not None:
            command += ["--robot", str(self.robot_file)]
        if self.fake_record is not None:
            command += ["--fake-record", str(self.fake_record)]
        # Its own session: a Ctrl-C at the terminal stays with the walking process.
        self.process = subprocess.Popen(  # noqa: S603
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True, bufsize=0,
            cwd=Path(__file__).resolve().parents[1],
        )
        ready, _, _ = select.select([self.process.stdout], [], [], wait_s)
        if not ready or self.process.stdout.readline() != READY:
            self.process.kill()
            msg = "the guard process did not start"
            raise RuntimeError(msg)
        os.set_blocking(self.process.stdin.fileno(), False)

    def _send(self, data: bytes) -> None:
        if self.process is None:
            return
        try:
            self.process.stdin.write(data)
        except (BlockingIOError, BrokenPipeError, ValueError):
            pass

    def heartbeat(self) -> None:
        self._send(HEARTBEAT)

    def pause(self) -> None:
        self._send(PAUSE)

    def finish(self) -> None:
        """The run stopped by itself: no takeover."""
        if self.process is None:
            return
        self._send(QUIT)
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
        self.process = None


def _alarm(text: str) -> None:
    """To the terminal. The guard's stdout is a pipe to the process it has just killed; its
    stderr is inherited, the one way left to reach the person."""
    try:
        print(text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _stop_and_tell(stop: Callable[[], list[str]], pause: Callable[[float], None] = time.sleep) -> list[str]:
    """The guard's stop, loudly: a stuck bus can block the write itself (how long is
    (assumption), a lab question), so the first line goes out before the first write."""
    _alarm("guard: taking over, stopping the chips. If this is the last line, the stop is stuck too: CUT THE POWER.")
    failures: list[str] = []
    for attempt in range(GUARD_STOP_ATTEMPTS):
        if attempt:
            pause(GUARD_STOP_PAUSE_S)
        try:
            failures = stop()
        except Exception as error:  # noqa: BLE001 - this is the last line of defence
            failures = [f"stop raised {error!r}"]
        if not failures:
            return []
        _alarm("guard: STOP FAILED: THE SERVOS MAY STILL BE DRIVEN. CUT THE POWER NOW.")
        for failure in failures:
            _alarm(f"  {failure}")
    return failures


def _guard_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="takes over the stop if the walking process dies")
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--robot", type=Path, default=None)
    parser.add_argument("--fake-record", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=GUARD_TIMEOUT_S)
    args = parser.parse_args(argv)
    for number in (signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP):
        signal.signal(number, signal.SIG_IGN)

    from bridge import fake_hw, hardware, mapping  # noqa: PLC0415

    if args.fake_record is not None:
        robot = fake_hw.fake_robot_map() if args.robot is None else mapping.RobotMap.load(args.robot)
        buses = fake_hw.FakeRig(record=args.fake_record).buses
    else:
        robot = mapping.RobotMap.load(args.robot)
        buses = hardware.open_buses(robot)
    chips = hardware.RobotHardware(robot, buses)

    def kill_parent() -> None:
        try:
            os.kill(args.parent, signal.SIGKILL)
        except OSError:
            pass

    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    failures: list[str] = []

    def stop() -> list[str]:
        failures[:] = _stop_and_tell(chips.stop_outputs)
        return failures

    outcome = guard_loop(sys.stdin.fileno(), stop, kill_parent, args.timeout)
    if outcome == "quit":
        return 0
    if failures:
        _alarm(f"guard: {outcome}: the stop failed. CUT THE POWER.")
        return EXIT_STOP_FAILED
    _alarm(f"guard: {outcome}: PWM stopped, as far as the chips acknowledged it")
    return 0


if __name__ == "__main__":
    sys.exit(_guard_main())
