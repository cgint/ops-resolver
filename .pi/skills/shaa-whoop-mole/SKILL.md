---
name: shaa-whoop-mole
description: ShAA (Shopping Ads Automation) bidder triage via Whoop! Mole (bidderId/catalogId) + how to interpret key fields (access errors, catalog import, churn signals)
---

# shaa-whoop-mole

This skill is for investigating **ShAA (Shopping Ads Automation)** configurations when you see terms like **Bidder**, **Whoop**, **catalog-import**, **GoogleShoppingAccessState**, or errors like **PermissionDeniedError**.

It documents how to use **Whoop! Mole** as the fastest “one-page snapshot” of a bidder + its catalog import status.

## Safety / privacy

Whoop! Mole output may contain **sensitive tokens** (notably `refreshToken` inside `CatalogImportDynStrategies` params).

- Do **not** paste tokens into tickets/chat.
- When copying snippets, **redact** token-like values.
- Treat the whole output as potentially sensitive because it may include deep links and identifiers.

### Recommended redaction

At minimum, redact:

- JSON field `"refreshToken": "…"`
- strings starting with `1//…` (common Google refresh token prefix)

## Quick usage

### Open in browser

- Bidder:
  - `https://whoop-mole.prod.whoop.smec.services/?bidderId=<ID>`
- Catalog:
  - `https://whoop-mole.prod.whoop.smec.services/?catalogId=<ID>`

### Fetch via CLI (useful for automation / copy-paste)

Whoop! Mole is HTML. The useful content is inside a `<pre>…</pre>` block.

#### Option A: `curl` + small Python extractor (recommended)

```bash
python - <<'PY'
import html, re, subprocess
bidder_id = 3612
url = f'https://whoop-mole.prod.whoop.smec.services/?bidderId={bidder_id}'
html_text = subprocess.check_output(['curl', '-sS', url], text=True)
pre = re.search(r"<pre>(.*)</pre>", html_text, re.S)
text = html.unescape(pre.group(1) if pre else html_text)
print(text)
PY
```

#### Option B: `requests` (works too)

```bash
python - <<'PY'
import html, re, requests
url = 'https://whoop-mole.prod.whoop.smec.services/?bidderId=3612'
html_text = requests.get(url, timeout=30).text
pre = re.search(r"<pre>(.*)</pre>", html_text, re.S)
text = html.unescape(pre.group(1) if pre else html_text)
print(text)
PY
```

## What to look at (in order)

### 1) Top red box: GoogleShoppingAccess

Example:

- `PermissionDeniedError - Last successful catalog-import done at 2025-06-15 07:30:39`

Interpretation:

- `PermissionDeniedError`: we (our OAuth / service identity) **no longer have permission** to access the Google Merchant Center / Content API for this account.
  - Typical causes: client revoked access, account ownership changes, OAuth consent removed, policies.
- `OAuthError`: token invalid/expired/refresh failure.
- “Last successful catalog-import …”: a **hard evidence timestamp** for the last time the catalog import actually succeeded.

Operational consequence:

- Even if other ShAA tasks still run (campaign generation/export), **catalog-based flows will be stale**.

### 2) Section “Bidder”: churn + activity signals

Key fields:

- `Account` / `Customer`:
  - `no cancellation specified` ≠ “active for sure”
  - but it means we have **no explicit churn/cancellation date** recorded in Whoop.
- `BiddingActive`:
  - if `no`, the bidder is intentionally off.
- `BiddingMode`:
  - `Booting` can mean “not enough fresh perf data” (but also often correlates with broken inputs).
- `LastCampaignExport`:
  - shows if exports *used to* happen and when they stopped.

### 3) Section “Catalog” vs “CatalogItemCountPerCountry”

This is important for the situation you described (stats seem to live longer than product data).

**Observed real-world pattern (bidderId 3612 and 3869):**

- `Catalog ... (items active/deleted: 0/0)`
- but `CatalogItemCountPerCountry AT: (items active/deleted: 94616/39780), DE: ..., IT: ...`

Interpretation:

- `Catalog (items active/deleted: …)` is the **current catalog state** (and can be `0/0`).
- `CatalogItemCountPerCountry` can reflect the **last known imported distribution** and can remain non-zero even when the current catalog is empty.

Action:

- Treat `Catalog (items ...)` as the primary truth for “do we currently have product data?”.
- Treat `CatalogItemCountPerCountry` as **historical/stale** unless you can confirm it is recomputed for the current import run.

### 4) “CatalogImportConfigurationId” and scheduling

Key fields:

- `Import-Schedule 'not-scheduled'`: nothing will run automatically.
- timestamps `(started: …, finished: …)` show the last attempt timeline.

If `not-scheduled` + old last success + access error → this is very likely a **dead pipeline** unless intentionally paused.

## Decision helper: is this a churned / unusable client?

Use this quick rubric:

1. **Hard stop (unusable right now)**
   - `GoogleShoppingAccessState = PermissionDeniedError` (or persistent OAuthError)
   - and last successful import is “long ago”
   - and catalog shows `0/0`

2. **Likely churn OR revoked permissions**
   - no cancellation date recorded, but all “last successful” timestamps are old
   - exports stopped months ago

3. **Still active but needs access fix**
   - cancellation not specified
   - but there is recent activity in other tasks
   - access error started recently

## Next steps (where to dig after Whoop! Mole)

Whoop! Mole output includes ready-made deep links:

- **GCP Logs queries** for BidderId / GoogleAdwordsAccountId / GoogleShoppingAccountId
- **Kibana TaskLog / ServiceLog** pre-filtered to bidderId(s) and `catalogImportConfigurationId`

Use those to answer:

- When did PermissionDenied start (first occurrence)?
- Which service is throwing it (whoop-backend vs catalog import worker, etc.)?
- Was there a manual change (token rotation, ownership change, re-linking MC↔Ads)?

Also sanity-check whether other bidder activities continue even when catalog import is broken:

- `LastPerformanceDataImport` can still be recent while `Last successful catalog-import` is old.
- `LastCampaignExport` can also be more recent than the last successful catalog import, meaning parts of ShAA may keep running on **stale catalog state**.

## Multi-market bidders (DE/IT, split configs)

When you see multiple bidders (e.g. DE + IT or SplitMaster/SplitWorker):

1) First check whether they share the same **GoogleShoppingAccountId**.

**Observed example:** bidderId `3612` (IT Standalone) and bidderId `3869` (DE SplitMaster) both show:

- `Shopping -> Id 126538647`
- `GoogleShoppingAccessState PermissionDeniedError`
- same `CatalogImportConfigurationId 2290`

If the underlying Shopping account is the same and access is denied at that level, **switching markets ("DE only") won’t fix access**.

2) Prefer the bidder/worker with:

- `GoogleShoppingAccessState = Valid`
- a recent successful `catalog-import`
- non-zero current `Catalog (items active/deleted …)`

If only one market still has valid access (and it’s a different Shopping account), it can be reasonable to temporarily restrict scope to that market until access is restored for the others.

## When reporting findings

Include:

- bidderId(s)
- `GoogleShoppingAccessState` + “last successful catalog-import” timestamp
- `Catalog (items active/deleted …)` current state
- `LastCampaignExport` timestamp

…and redact any token-like values.
