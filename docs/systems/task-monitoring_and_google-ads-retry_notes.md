# TaskMonitoring + Google Ads retry/backoff — operational notes (general)

Scope: General operational/debugging knowledge for SMEC services that use
- `commons-spring-monitoring` TaskMonitoring (workflow/task health)
- `commons-google` Google Ads API client wrappers (retry/backoff)

This doc intentionally avoids customer/bidder-specific details.

---

## 1) TaskMonitoring (commons-spring-monitoring)

### 1.1 How TaskMonitoring thresholds are configured

TaskMonitoring resolves thresholds from **Spring properties** using the following key scheme:

- Base prefix: `taskMonitoring.thresholds`
- **Group**: workflow name (e.g. `ShoppingAdsDatletWorkflow`)
- **Name**: step name (e.g. `exportAdwordsCampaigns`)

Supported keys (seconds):

- Global defaults:
  - `taskMonitoring.thresholds.waitTime.warning`
  - `taskMonitoring.thresholds.waitTime.error`
  - `taskMonitoring.thresholds.runTime.warning`
  - `taskMonitoring.thresholds.runTime.error`

- Per-workflow (group):
  - `taskMonitoring.thresholds.<group>.waitTime.warning`
  - `taskMonitoring.thresholds.<group>.waitTime.error`
  - `taskMonitoring.thresholds.<group>.runTime.warning`
  - `taskMonitoring.thresholds.<group>.runTime.error`

- Per-step (group + name):
  - `taskMonitoring.thresholds.<group>.<name>.waitTime.warning`
  - `taskMonitoring.thresholds.<group>.<name>.waitTime.error`
  - `taskMonitoring.thresholds.<group>.<name>.runTime.warning`
  - `taskMonitoring.thresholds.<group>.<name>.runTime.error`

Precedence (most specific wins):
1. group + name
2. group
3. global

### 1.2 What makes a service look “DOWN”

The Spring Boot `HealthIndicator` for TaskMonitoring marks:
- a **step** as `DOWN` if its **error count > 0**
- the **service** as `DOWN` if **any step** is `DOWN`

Important implication:
- Raising only `warning` thresholds will not prevent `DOWN`.
- If the goal is “don’t page/go red for this one step (temporarily)”, you typically need to increase the `*.error` thresholds.

### 1.3 “Disabling monitoring for one step” (practical pattern)

There is no general-purpose “ignore/exclude this step” property in TaskMonitoring.
A low-risk operational workaround to effectively silence `DOWN` for a single step is:

- set that step’s `waitTime.error` and/or `runTime.error` thresholds to a very large value.

Example (1 year):
```properties
# effectively prevents TaskMonitoring health from going DOWN due to runtime for this step
taskMonitoring.thresholds.<group>.<step>.runTime.error=31536000

# optionally also silence DOWN due to waiting (queue/lock)
taskMonitoring.thresholds.<group>.<step>.waitTime.error=31536000
```

Keep in mind this does not fix root cause; it only prevents TaskMonitoring from marking the service DOWN because of this step.

### 1.4 External/dynamic threshold suppliers (per-tenant/per-account logic)

TaskMonitoring supports *optional* dynamic threshold suppliers via:
- Spring beans implementing `TaskMonitor.ThresholdSupplier` (ordered chain)
- a dynamic strategy at path:
  - `/taskMonitor/thresholdSupplier`

For performance reasons, some services may disable external/dynamic suppliers via:

```properties
taskMonitoring.thresholds.suppliers.external.ignore=true
```

If this is enabled, “per-customer” thresholds via DB/dynamic strategies will not take effect.

### 1.5 Useful pointers (code concepts)

Key components:
- `TaskMonitor.SpringPropertyThresholdSupplier`: resolves keys described above
- `TaskMonitoringHealthIndicator`: maps error-count to DOWN/UP
- `TaskMonitoringWorkflow`: periodically computes health statistics

---

## 2) Google Ads API retries/backoff (commons-google)

### 2.1 Why Ads-related steps can run very long without doing much work

The Google Ads client wrapper uses Spring Retry with:
- a relatively high retry attempt count
- backoff that can sleep between retries

This can cause steps to “hang” for long periods when the remote API is unstable.

### 2.2 Which errors are treated as retryable (high-level)

The retryability logic typically treats as retryable:
- I/O problems (`IOException`)
- gRPC `Unavailable` / certain `Internal`/`Cancelled` patterns
- Google Ads exceptions that include retryable error codes, notably:
  - quota/internal errors
  - **database concurrent modification** (`CONCURRENT_MODIFICATION`)

Operational implication:
- repeated remote concurrency conflicts can extend runtime dramatically.

### 2.3 Backoff/attempt parameters matter

When investigating long runtimes:
- identify the wrapper’s `maxAttempts`
- identify min/max backoff (sleep) time

If the logs show repeated retryable errors every N seconds/minutes, the step’s wall-clock runtime will be dominated by backoff sleeps.

---

## 3) Operational entry points / noteworthy links (evergreen)

### 3.1 Whoop “mole” diagnostic page

A useful first stop for Whoop ecosystem debugging:

- `https://whoop-mole.prod.whoop.smec.services/?bidderId=<id>`

What it’s good for:
- surfacing *high-level* access failure states (e.g. OAuth/access problems)
- showing links that jump directly to log searches (Kibana / GCP Logs)
- showing key entity metadata (account/customer/bidder) for correlation

Tip: use `curl -L` to fetch HTML quickly when you don’t want the UI.

### 3.2 Logs

Common places to verify “why a step is long-running”:
- Kibana dashboards/queries (service/task logs)
- Google Cloud Logs query (when services run in GCP)

General approach:
1. locate the step start log line
2. locate the step end/summary log line
3. if start exists but end does not: investigate retries/backoff, lock requeue loops, or upstream API issues

---

## 4) General troubleshooting heuristics

- If TaskMonitoring shows DOWN for a workflow step, confirm whether it’s:
  - **wait time** (queued / lock contention)
  - **run time** (actual execution)

- If a step interacts with external APIs:
  - look for retryable error codes + backoff intervals
  - long runtime can be mostly sleep/retry, not CPU/DB load

- Prefer root-cause fixes (API stability, concurrency control, batching) over permanently increasing monitoring thresholds.
