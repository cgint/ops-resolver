# Most noteworthy takeaways: tool-using AI agents (session 2025-12-09)

## Executive summary
This session demonstrates how a tool-using AI agent can **turn a vague goal (“list BigQuery instances I have access to”) into an executable investigation**, rapidly **navigate project/dataset/table discovery**, and then **adapt queries based on concrete error feedback** (partition elimination) to reach correct results.

## 1) Agents translate intent into an action plan (and can recover when the first guess is wrong)
- The user request was imprecise (“BigQuery instances”), but the agent translated it into practical discovery steps: first enumerate projects, then determine the active project, then list datasets.
- Even when the initial `gcloud projects list` produced an overwhelming output, the user could steer (“just use the current active once”), and the agent immediately pivoted.

**Why this matters:** users often don’t know the exact CLI/API sequence; the agent can propose and execute the sequence and adjust in response to human feedback.

## 2) Closed-loop execution: tool output becomes input for the next step
A core benefit shown here is the **tight feedback loop**:
1. Agent runs `gcloud config get-value project` → learns active project is `smec-platform-data-prod`.
2. Agent runs `bq ls` against that project → observes empty output.
3. Agent retries with alternative parameters (`--format=json`, `--location=EU/US`) → tests hypotheses about why it’s empty.
4. User switches target project (`smec-client-smec-dev`) → agent executes and gets a rich dataset listing.

**Why this matters:** this is the “agentic” part—progress is driven by *real system state*, not model guesses.

## 3) Fast exploratory data workflow (discovery → schema → sample → aggregation)
Once in the right project, the agent executes a classic analytics exploration chain:
- **Discover datasets:** `bq ls --project_id=smec-client-smec-dev`
- **Inspect dataset contents:** `bq ls ... ads_performance_data`
- **Fetch schema:** `bq show --schema ... ads_performance_LandingPagePerformance_v1`
- **Run sample queries and then answer business questions** (impressions for TABLET in Nov 2025, then row counts, then combined metrics).

**Why this matters:** it compresses what is usually a multi-minute (or multi-hour) “tab switching” workflow into a single conversational thread with auditable commands.

## 4) Self-correction from errors (partition filter requirement)
A standout example of “feedback-aware” behavior:
- The agent tried a naive sample query:
  - `SELECT * ... LIMIT 5`
- BigQuery returned a concrete error:
  - “Cannot query … without a filter over column(s) 'performanceDate' that can be used for partition elimination”
- The agent adjusted the query correctly by adding:
  - `WHERE performanceDate = DATE("2025-11-01")`

**Why this matters:** tool-using agents can treat errors as structured signals and iterate to a valid solution without the user needing BigQuery expertise.

## 5) Higher-level answers are grounded in verified computation
Instead of “hallucinating” metrics, the agent computed and then reported:
- `total_impressions = 12,698,755`
- `total_entries = 3,523,402`
- Combined in one query on request.

**Why this matters:** this shows the key trust advantage of tool-augmented agents: *numbers come from the system*, and the exact query is visible.

## 6) Guardrails and operational signals are part of the loop
Two notable safety/ops signals appear:
- **User cancellations** (multiple “Request cancelled.” events) show the human can stop runaway/slow exploration.
- **Loop detection** (“A potential loop was detected… halted.”) shows the platform can protect against repetitive tool-call patterns.

**Why this matters:** practical agent deployments need both user interruptibility and automated guardrails.

## Appendix: key tool calls (high signal)
- Context selection: `gcloud config get-value project`
- Dataset discovery: `bq ls --project_id=smec-client-smec-dev`
- Schema introspection: `bq show --schema --project_id=... ads_performance_data.ads_performance_LandingPagePerformance_v1`
- Correct sampling with partition filter: `bq query ... WHERE performanceDate = DATE("2025-11-01") LIMIT 5`
- Metric computation: `bq query ... SELECT SUM(metrics.impressions), COUNT(*) ... WHERE segments.device = "TABLET" AND performanceDate BETWEEN ...`
