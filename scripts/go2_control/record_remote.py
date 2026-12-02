"""Read-only Go2 remote/state/request recording via an authenticated SSH connection."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import time

REMOTE = (Path(__file__).resolve().parents[2] / 'navgpt/robot/ssh_capture.py').read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="unitree@192.168.100.100")
    parser.add_argument("--control-path")
    parser.add_argument("--interface", default="br0")
    parser.add_argument("--python", default="~/miniconda3/envs/go2/bin/python")
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--motor-telemetry", action="store_true",
                        help="Also record joint targets and measured joint states from onboard DDS.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.duration <= 3600:
        parser.error("duration must be in (0, 3600]")
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
               "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
    if args.control_path:
        command += ["-S", args.control_path]
    # Expand only the conventional home-relative interpreter prefix on the remote.
    interpreter = shlex.quote(args.python)
    if args.python.startswith("~/"):
        interpreter = '"$HOME"/' + shlex.quote(args.python[2:])
    remote = (interpreter + " -u -c " + shlex.quote(REMOTE) + " "
              + shlex.quote(args.interface) + " " + str(args.duration))
    if args.motor_telemetry:
        remote += " 0.02 rt/wirelesscontroller --motor-telemetry"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    started = time.monotonic()
    print("Recording", args.output.resolve(), flush=True)
    process = subprocess.Popen(command + [args.host, remote], stdout=subprocess.PIPE,
                               text=True)
    try:
        with args.output.open("x", encoding="utf-8") as log:
            for line in process.stdout:
                item = json.loads(line)
                item["local_received_monotonic"] = time.monotonic()
                item["local_received_at"] = datetime.now().astimezone().isoformat()
                log.write(json.dumps(item, ensure_ascii=False) + "\n")
                log.flush()
                counts[item["kind"]] += 1
                if time.monotonic() - started >= 1:
                    print("Received", dict(counts), flush=True)
                    started = time.monotonic()
        code = process.wait(timeout=5)
        if code:
            raise SystemExit("SSH recorder exited with code " + str(code))
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()
    print("Saved", dict(counts), flush=True)


if __name__ == "__main__":
    main()
