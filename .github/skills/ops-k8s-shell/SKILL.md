---
name: ops-k8s-shell
description: Run restricted kubectl commands (get/logs/describe/config) via ops-resolver's kubectl_shell safety wrapper. Use for Kubernetes cluster inspection.
---

# ops-k8s-shell

This skill exposes ops-resolver's `kubectl_shell()` tool via a CLI bridge.

## Setup

Run commands from the **repo root**.

Use `uv` to ensure the correct Python environment:

```bash
uv run python src/pi_skill_bridge.py --help
```

## Usage

### Run allowlisted kubectl commands

Pass the kubectl command either as a quoted string:

```bash
uv run python src/pi_skill_bridge.py k8s "kubectl get pods -A"
```

Or as separate arguments:

```bash
uv run python src/pi_skill_bridge.py k8s kubectl get pods -A
```

### Examples

```bash
uv run python src/pi_skill_bridge.py k8s "kubectl get namespaces"
uv run python src/pi_skill_bridge.py k8s "kubectl describe pod my-pod -n my-ns"
uv run python src/pi_skill_bridge.py k8s "kubectl logs my-pod -n my-ns"
```

## Safety / Restrictions

The underlying implementation (`src/tool_shell.py:kubectl_shell`) only allows commands starting with:
- `kubectl get`
- `kubectl logs`
- `kubectl describe`
- `kubectl config get-`
- `kubectl config view`

Other commands will be rejected.
