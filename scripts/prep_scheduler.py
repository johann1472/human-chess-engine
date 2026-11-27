#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rolling scheduler for data-prep CPU pods (runs on your own machine, e.g. Termux).

Keeps up to --slots pods running (RunPod caps concurrent CPU vCPUs per account). Every few
seconds it reads each running pod's log on the network volume via S3 (rclone remote); when
the log shows EXIT_CODE, it deletes that pod over the REST v2 API and starts the next month.

  RUNPOD_API_KEY=... python scripts/prep_scheduler.py --volume qlu1oicliv --dc EU-RO-1 \
      --rclone-remote runpod-eu-ro-1 2026-02 2026-01 2025-12 2025-11
  Use --adopt to also manage already-running pods named hce-prep-*.
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request

API = "https://api.runpod.io/v2"
CMD = ("mkdir -p /workspace/logs; L=/workspace/logs/prep_$OUT.log; { date; (command -v zstd || "
       "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd git)) >/dev/null; "
       "pip install -q --break-system-packages chess numpy 2>/dev/null || pip install -q chess numpy; "
       "rm -rf /root/hce; git clone -q https://github.com/johann1472/human-chess-engine /root/hce; "
       "python3 -u /root/hce/prep/prepare.py --out /workspace/data/$OUT --months $MONTH "
       "--positions-per-bucket $PPB --time-budget $BUDGET --workers $WORKERS $EXTRA; echo EXIT_CODE $?; date; } "
       ">> $L 2>&1; sleep infinity")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def api(method, path, body=None):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"],
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    return json.loads(data) if data else None


def log_tail(remote, volume, out):
    r = subprocess.run(["rclone", "cat", f"{remote}:{volume}/logs/prep_{out}.log"],
                       capture_output=True, text=True, timeout=60)
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("months", nargs="*")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--dc", required=True)
    ap.add_argument("--rclone-remote", required=True)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--vcpu", type=int, default=16)
    ap.add_argument("--ppb", default="1700000")
    ap.add_argument("--budget", default="360")
    ap.add_argument("--val-month", default=None, help="run this month first as the validation set")
    ap.add_argument("--extra", default="", help="extra prepare.py args, e.g. '--only-below 1000'")
    ap.add_argument("--adopt", action="store_true")
    ap.add_argument("--poll", type=float, default=5)
    args = ap.parse_args()

    queue = [("val", args.val_month, "250000")] if args.val_month else []
    queue += [(f"train_{m}", m, args.ppb) for m in args.months]
    active = {}  # pod id -> out name
    if args.adopt:
        pods = api("GET", "/pods")
        pods = pods.get("pods", pods) if isinstance(pods, dict) else pods
        for p in pods:
            if p["name"].startswith("hce-prep") and p.get("status") == "RUNNING":
                active[p["id"]] = p["env"]["OUT"]
        log(f"adopted {len(active)} pods: {sorted(active.values())}")

    t0 = time.time()
    while queue or active:
        while queue and len(active) < args.slots:
            out, month, ppb = queue.pop(0)
            body = dict(name=f"hce-prep-{out.replace('train_', '')}", cpu=dict(id="cpu3c", vcpuCount=args.vcpu),
                        dataCenterIds=[args.dc], image="runpod/base:1.4.0-ubuntu2404", disk=20,
                        mounts=dict(network=[dict(volumeId=args.volume, path="/workspace")]),
                        env=dict(MONTH=month, OUT=out, PPB=ppb, BUDGET=args.budget, WORKERS=str(args.vcpu),
                                 EXTRA=args.extra),
                        entrypoint=["/bin/bash", "-c"], cmd=[CMD])
            try:
                p = api("POST", "/pods", body)
            except urllib.error.HTTPError as e:
                log(f"create {out} failed: {e.code} {e.read()[:200]!r}; retry in 30 s")
                queue.insert(0, (out, month, ppb))
                time.sleep(30)
                break
            active[p["id"]] = out
            log(f"STARTED {out} on pod {p['id']} (${p.get('cost')}/h)")
        for pid, out in list(active.items()):
            text = log_tail(args.rclone_remote, args.volume, out)
            if "EXIT_CODE" in text:
                done = [l for l in text.splitlines() if " done: " in l or "EXIT_CODE" in l or "WARNING" in l]
                api("DELETE", f"/pods/{pid}")
                del active[pid]
                log(f"FINISHED {out}, deleted pod {pid}: {' | '.join(done)[:220]}")
        time.sleep(args.poll)
    log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
