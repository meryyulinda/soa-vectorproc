"""End-to-end demo: start the SOA, run one job per branch of the slide's workflow, print the paths taken.

    python run_demo.py            # ~20 s, writes results/ and logs/
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time

import httpx

from soa import client
from soa.launcher import ROOT, Stack


def scenarios(stack: Stack):
    A, B = stack.provider_urls["LabA"], stack.provider_urls["LabB"]

    def reset():
        for u in (A, B):
            client.set_faults(u)
        httpx.post(f"{stack.setup_url}/admin/reset-penalties")

    yield ("1. Happy path (saxpy)", lambda: reset(),
           [dict(op="saxpy", length=200_000, scalars={"a": 2.5}, seed=1)])
    yield ("2. No processor -> Restart", lambda: (reset(), client.set_faults(A, busy_next=1),
                                                  client.set_faults(B, busy_next=1)),
           [dict(op="dot", length=200_000, seed=2)])
    yield ("3. Download data Fail -> release + Restart -> other lab", lambda: (reset(),
                                                                                client.set_faults(A, fail_init_next=1)),
           [dict(op="norm", length=200_000, seed=3)])
    yield ("4. Results lost (provider too slow) -> Restart elsewhere", lambda: (reset(),
                                                                                 client.set_faults(A, compute_delay=5)),
           [dict(op="add", length=200_000, seed=4, timeout=1.5)])
    yield ("5. Contention: 6 jobs, 3 processors", lambda: (reset(), client.set_faults(A, compute_delay=1),
                                                           client.set_faults(B, compute_delay=1)),
           [dict(op="multiply", length=100_000, seed=10 + i) for i in range(6)])


def main():
    report = []
    print("Starting registry, VectorProcService@LabA, VectorProcService@LabB, SetupComputation ...")
    with Stack() as stack:
        for s in httpx.get(f"{stack.registry_url}/registry/services").json():
            print(f"  registry: {s['name']:<28} {s['interface']}/v{s['version']}  {s['url']}  {s['metadata'].get('location', '')}")
        setup = client.find_setup_service(stack.registry_url)  # consumer finds the service by interface
        for title, prepare, jobs in scenarios(stack):
            prepare()
            print(f"\n=== {title}")
            t0 = time.time()
            with cf.ThreadPoolExecutor(len(jobs)) as ex:
                ids = [client.submit(setup, **j) for j in jobs]
                done = list(ex.map(lambda i: client.wait(setup, i), ids))
            for j in done:
                r = j["result"] or {}
                print(f"  job {j['job_id']}  {j['status']:<9} provider={j['provider']}  restarts={j['restarts']}  "
                      f"verified={r.get('verified')}  via={r.get('delivered_via')}  {j['elapsed']}s")
                if len(done) <= 2:
                    print(f"    path: {client.trace(j)}")
                report.append({"scenario": title, **{k: v for k, v in j.items() if k != "history"}})
            print(f"  wall time {time.time() - t0:.2f}s")
    out = ROOT / "results" / "demo_report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    ok = sum(r["status"] == "COMPLETED" and (r["result"] or {}).get("verified") for r in report)
    print(f"\n{ok}/{len(report)} jobs completed with verified results. Report: {out.relative_to(ROOT)}; "
          f"per-job results + event history: results/<job_id>/; service logs: logs/")
    return 0 if ok == len(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
