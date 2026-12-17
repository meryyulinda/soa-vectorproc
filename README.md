# Vector processing as a service

This project is a small, runnable service-oriented architecture (SOA) for the high-performance-computing example in Chapter 1 (*Interacting workflows*). A research lab offers its vector-processing computer as a web service, **VectorProcService**. A client-side service, **SetupComputation**, finds a lab through a **service registry**, books a processor, sends it the data, starts the computation and stores the results on the local machine.

Everything is plain Python: FastAPI for the services, httpx for calls between them, NumPy for the vector maths. A full demo runs in about 10 seconds on a laptop.

---

## 1. The problem in one picture

The slide shows two workflows, one per service. They talk to each other by messages (the dashed arrows):

```mermaid
sequenceDiagram
    participant C as Consumer
    participant R as Service Registry
    participant S as SetupComputation
    participant V as VectorProcService (Lab A / Lab B)
    S->>R: register "ComputationSetup/v1"
    V->>R: register "VectorProcessing/v1" (+ location, processors, contract URL)
    C->>R: find "ComputationSetup"
    C->>S: POST /v1/jobs
    S->>R: find "VectorProcessing"
    S->>V: Request processor  →  Check Availability
    V-->>S: offer (or "no processor" → Restart)
    S->>V: Setup job parameters  →  Allocate resources
    S->>V: Download data  →  Initialise
    V-->>S: OK (or Fail → release + Restart)
    S->>V: Start computation  →  Compute (runs asynchronously)
    V-->>S: Return results  →  Store results  (callback)
    S->>S: Report completion
```

### Slide → code mapping

| Slide step | Where it lives | Message to the other service |
|---|---|---|
| **SetupComputation** (upper pool) | `workflow.yaml` (control flow) + `soa/setup_service.py` (one function per step) | |
| Request processor | `request_processor()` | `POST /v1/availability` |
| Setup job parameters | `setup_job_parameters()` | `POST /v1/allocations` |
| Download data | `download_data()` | `PUT /v1/allocations/{id}/data` |
| Start computation | `start_computation()` | `POST /v1/allocations/{id}/compute` |
| Store results | `store_results()` | receives `POST /v1/callbacks/{job}/results` |
| Report completion | `report_completion()` | — |
| Restart (on *No processor* / *Fail*) | `restart()` | — |
| **VectorProcService** (lower pool) | `soa/vectorproc_service.py` | |
| 1. Check Availability | `check_availability()` | answers Request processor |
| 2. Allocate resources | `allocate()` | |
| 3. Initialise | `initialise()` | answers Download data (OK / Fail) |
| (Compute) | `compute()` → `kernels.run_parallel()` | |
| 4. Return results | `return_results()` | calls Store results back |

The "vector processor" is simulated: each array is split into *lanes* (chunks) that are processed in parallel threads, and reductions such as `dot` and `norm` are combined from partial results. Supported operations are `add`, `multiply`, `saxpy` (a·x + y), `dot`, `sum` and `norm`.

---

## 2. Quick start

```bash
python -m pip install -r requirements.txt     # Python 3.10+
python run_demo.py                            # starts 4 services, runs 10 jobs, shuts down
python -m pytest                              # 29 tests, ~15 s
```

`run_demo.py` starts each service as its own process: the registry, two labs (LabA has 2 processors × 4 lanes, LabB has 1 processor × 8 lanes) and SetupComputation. It then sends one job through each branch of the diagram:

```
=== 1. Happy path (saxpy)
  path: Request processor -> Setup job parameters -> Download data -> Start computation -> Store results -> Report completion
=== 2. No processor -> Restart
  path: Request processor [no_processor] -> Restart -> Request processor -> ... -> Report completion
=== 3. Download data Fail -> release + Restart -> other lab
  path: ... -> Download data [fail] -> <release:VectorProcService@LabA> -> Restart -> ... (LabB) -> Report completion
=== 4. Results lost (provider too slow) -> Restart elsewhere
=== 5. Contention: 6 jobs, 3 processors      (3 jobs run at once; the other 3 restart until a processor frees up)
10/10 jobs completed with verified results.
```

The failures are injected on purpose through `POST /admin/faults` on each lab, so every run follows the same paths. Each result is checked against a plain NumPy computation (`verified=True`).

**Outputs**
- `results/<job_id>/result.npy`: the computed result ("stored on the local computer").
- `results/<job_id>/result.json`: summary (lab, processor, lanes, compute time, whether it was verified).
- `results/<job_id>/history.jsonl`: the event history, one line per step, with its outcome and timing.
- `results/demo_report.json` and `logs/*.log` (one log per service).

---

## 3. Running the services by hand or on several machines

Each service is an ordinary program. To spread them over machines, use `--host 0.0.0.0` and give each service a `--public-url` that the other machines can reach.

```bash
python -m soa.registry --port 8500
python -m soa.vectorproc_service --name LabA --port 8601 --processors 2 --lanes 4 --location "Edinburgh"
python -m soa.vectorproc_service --name LabB --port 8602 --processors 1 --lanes 8 --location "Taipei"
python -m soa.setup_service --port 8700
python -m soa.client --op dot --length 200000        # a consumer: finds SetupComputation via the registry
```

Every service publishes its contract (OpenAPI) at `/openapi.json`, with interactive docs at `/docs`. For example, open `http://127.0.0.1:8601/docs` to try the lab's operations one at a time.

---

## 4. Design choices (and what they add beyond the slide)

The slide shows the "happy" logic. A real distributed system also has to cope with lost messages, crashed clients and two clients asking for the same processor. The design follows current practice for service orchestration:

1. **Orchestration as a saga.** SetupComputation is the central coordinator, which is the *orchestrated saga* pattern. When a step succeeds, its undo action (*compensation*) is recorded. Before a Restart, or when the job gives up, the recorded compensations run in reverse order. Concretely, a processor booked by *Setup job parameters* is released before retrying elsewhere, so a failed attempt never leaves a lab's processor stuck. (See Microsoft's and AWS's saga pattern guides, and microservices.io.)

2. **The workflow is data, not code.** `workflow.yaml` is a small BPMN-like state machine: steps, gateways on outcomes, compensations and loop limits. It is run by `soa/engine.py`. You can change the composition (for example, add a step) without touching the services.

3. **Business outcomes are separate from transient faults.** This follows the approach of durable-execution engines such as Temporal. Network errors, HTTP 429 and HTTP 5xx are retried automatically with exponential backoff and jitter (`RetryPolicy`). Answers like *no processor* or *Initialise failed* are not errors: they are outcomes that the workflow's gateways route to Restart. The engine also keeps an event history of every step, as Temporal does.

4. **Fixes for problems the slide does not show:**
   - **Check-then-allocate race.** *Check Availability* returns a 10-second **offer** that reserves the processor. Without it, two clients could both see "available" and then fight over the same processor.
   - **Idempotent allocation.** *Allocate* accepts an `Idempotency-Key`, so a retried request never books two processors.
   - **Leases.** Each allocation has a 30-second lease. If a client crashes, the lab reclaims the processor on its own. This is the safety net in case a compensation never runs.
   - **Callback with a polling fallback.** *Return results* is an asynchronous callback, the dashed arrow back to *Store results*. If the callback is lost, SetupComputation polls `GET /results` instead.
   - **Integrity.** Arrays travel as base64 with a SHA-256 checksum. If the data is corrupted in transit, *Initialise* returns `Fail`.
   - **Provider choice.** A lab that just failed is tried last for 30 seconds, so a Restart moves to another lab.
   - **Bounded Restart.** The slide's Restart loop has no exit. Here it is limited to 6 restarts (`max_visits`), after which the job ends as `FAILED` with everything released.
   - **Registry health.** Entries expire if a service stops sending heartbeats, so dead labs are not handed out.

5. **Extra branches.** Three outcomes are not drawn on the slide: `rejected` (the offer expired), `lost` (results never arrived) and hard errors. They all lead into the slide's own Restart path, so the diagram's structure is unchanged. They are marked `(ext)` in `workflow.yaml`.

**Why not use Temporal or Camunda directly?** Either would need a separate server cluster, which is too much for an assignment. `soa/engine.py` is about 135 lines that implement the same ideas (activities, outcomes, compensation, event history). The trade-off is that its history is written to disk for auditing but is not replayed after a crash. A production version would put these activities into Temporal workflows.

---

## 5. Project layout

```
workflow.yaml               SetupComputation's workflow (the composition)
soa/registry.py             service registry: register / heartbeat / discover by interface
soa/vectorproc_service.py   VectorProcService: Check Availability, Allocate, Initialise, Compute, Return results
soa/setup_service.py        SetupComputation: workflow activities + job API + results callback
soa/engine.py               workflow engine (gateways, saga compensation, loop limits, event history)
soa/kernels.py              parallel vector kernels + NumPy references
soa/common.py               wire format, retry policy, registry client
soa/launcher.py, client.py  start everything locally; consumer helper / CLI
run_demo.py                 the 5 scenarios above
tests/                      unit tests (kernels, engine paths) + system tests (real processes over HTTP)
```

## 6. Limitations

- All state is kept in memory. Restarting a service loses its jobs and allocations; the leases and registry TTLs keep the rest of the system consistent.
- There is no authentication or TLS. Put the services behind HTTPS and API keys (or mTLS) before exposing them outside a lab network.
- Data is sent inline as JSON, which suits arrays of up to a few million values. For larger data, *Download data* should send a URL to object storage instead.

## References

- Saga pattern: https://learn.microsoft.com/azure/architecture/patterns/saga · https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/saga.html · https://microservices.io/patterns/data/saga
- Durable execution, retry policies and idempotency (Temporal): https://docs.temporal.io/encyclopedia/retry-policies · https://temporal.io/blog/idempotency-and-durable-execution
- Sommerville, *Software Engineering*, chapter on service-oriented software engineering (source of the workflow).
