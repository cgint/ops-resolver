# Why and What: Integrating Ops Resolver Tools as Pi Agent Skills

## Why

### Summary
The `pi-coding-agent` (the environment this project is running in) supports "Skills" which are self-contained capability packages. By exposing the Ops Resolver's specialized tools (Kubernetes, GCP Logging, and OpsGenie) as Pi Skills, the agent can use its own built-in `bash` and `read` tools to perform operations directly from the Pi interface, without needing to run the separate `main_dspy.py` loop. This brings the "Ops Resolver" intelligence directly into the Pi environment.

### Original user request (verbatim)
"create another openspec change that proposed creating skills for pi-coding-agent (you aka the environment we are currently in) under .pi/ - seawrch web to know how the best practices are for that --- those skills should be exactly the tools from ops-resolver - the goal is to have an environment for pi-coding-agent to be able to act like ops-resolver is meant to act but inside pi-coding-agent itself and allow access and know-how on how to work with remote systems through those skills that have to be located in this projects directory not in the overall system location"

## What Changes
- **Local Skills Directory**: Creation of a `.pi/skills/` directory within the project root.
- **Skill Implementations**:
  - `ops-k8s-shell`: A skill wrapping the restricted `kubectl` shell logic.
  - `ops-gcp-logs`: A skill wrapping the AI-filtered GCP logging retrieval.
  - `ops-genie`: A skill wrapping the OpsGenie alert management tools.
- **Skill Infrastructure**: Each skill will consist of a `SKILL.md` (frontmatter + instructions) and necessary shim scripts to call the existing Python tool logic.

## Capabilities

### New Capabilities
- `pi-agent-skills-integration`: The ability for the Pi agent to discover and execute Ops Resolver tools as native Pi skills.

## Impact
- **Project Structure**: Adds a `.pi/skills/` hierarchy.
- **Discovery**: Pi will automatically detect these skills because they are in the project's `.pi/skills/` folder.
- **Tooling**: Requires the existing Python environment to be functional so the skills can invoke the Python scripts.
