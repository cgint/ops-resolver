import json
import dspy # type: ignore[import-untyped]
import subprocess
import logging
import argparse
import glob
from datetime import datetime, UTC
from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv
from tool_shell import get_kubectl_shell_tool
from tool_gcloud_log_agent_filter import get_gcloud_logging_read_command_tool
from tool_opsgenie import (
    get_opsgenie_fetch_alerts_tool,
    get_opsgenie_fetch_single_alert_tool,
    get_opsgenie_update_alert_tool,
)

class HistoryItem(BaseModel):
    """Represents a single turn in the conversation history."""
    question: str
    answer: str

class OpsResolverSignature(dspy.Signature): # type: ignore
    history: List[HistoryItem] = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()

def parse_history_file(path: str) -> HistoryItem:
    """Parses a HistoryItem from a final_answer.md file."""
    with open(path, "r") as f:
        content = f.read()
    
    # Simple extraction based on the known format
    try:
        mission_part = content.split("# Mission to accomplish")[1].split("# Outcome")[0].strip()
        outcome_part = content.split("# Outcome")[1].split("# Metadata")[0].strip()
        return HistoryItem(question=mission_part, answer=outcome_part)
    except IndexError:
        logging.error(f"Failed to parse history file: {path}. Ensure it follows the expected format.")
        raise ValueError(f"Invalid history file format: {path}")

def load_history_from_files(paths: List[str]) -> List[HistoryItem]:
    """Loads and sorts history from multiple markdown files, supporting globs."""
    expanded_paths = []
    for p in paths:
        if any(char in p for char in ["*", "?", "["]):
            expanded_paths.extend(glob.glob(p, recursive=True))
        else:
            expanded_paths.append(p)
    
    # Filter for only .final_answer.md files
    history_files = [p for p in expanded_paths if p.endswith(".final_answer.md")]
    
    if not history_files:
        logging.warning("No .final_answer.md files found in the provided paths.")
        return []

    # Sort files: first by session timestamp (filename base), then by index
    def sort_key(path: str) -> tuple[str, int]:
        index = 0
        try:
            parts = path.split(".")
            for i, p in enumerate(parts):
                if p.isdigit() and i > 0 and parts[i+1] == "final_answer":
                    index = int(p)
                    break
        except (ValueError, IndexError):
            pass
        # The base is the filename without the .X.final_answer.md part
        base = path.replace(f".{index}.final_answer.md", "")
        return (base, index)

    sorted_paths = sorted(history_files, key=sort_key)
    
    history = []
    for p in sorted_paths:
        try:
            history.append(parse_history_file(p))
            logging.info(f"Loaded history from: {p}")
        except Exception as e:
            print(f"Warning: Skipping {p} due to error: {e}")
    return history

def setup_logging() -> str:
    """Sets up a file-based logger for the application."""
    log_filename = f"logs/dspy-log-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
    
    # Configure the root logger to capture everything from DSPy
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        filename=log_filename,
        filemode='w'
    )
    
    # Add a stream handler to also print logs to the console for real-time feedback
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)

    return log_filename

def _print_tool_availability_summary() -> None:
    import os
    import shutil

    def yn(x: bool) -> str:
        return "yes" if x else "no"

    kubectl_ok = shutil.which("kubectl") is not None
    genie_ok = bool(os.getenv("GENIE_KEY"))

    print("\n=== Tool availability ===")
    print(f"kubectl_shell: {yn(kubectl_ok)}" + ("" if kubectl_ok else " (kubectl not found in PATH)"))
    print("gcloud_logging_read_command: yes (library-based; auth may still be required)")
    print(f"opsgenie tools: {yn(genie_ok)}" + ("" if genie_ok else " (set env var GENIE_KEY)"))
    print("=========================\n")


# Load environment variables from .env file
load_dotenv()

# Configure DSPy with Gemini 2.5 Flash via Vertex AI (same as main.py)
# gemini_thinking = dspy.LM('vertex_ai/gemini-2.5-flash', thinking={"type": "enabled", "budget_tokens": 128})
gemini_no_thinking = dspy.LM('vertex_ai/gemini-2.5-flash', reasoning_effort="disable")
gemini = gemini_no_thinking
dspy.configure(lm=gemini, track_usage=True)

def setup_gcp_context(project: str | None, cluster: str | None) -> None:
    """
    Set up GCP project and K8s cluster context using gcloud commands.
    """
    if project:
        subprocess.run(["gcloud", "config", "set", "project", project], check=True)
        print(f"Switched to GCP project: {project}")
    
    if cluster:
        assert project is not None, "cluster requires project to be set"
        subprocess.run([
            "gcloud", "container", "clusters", "get-credentials", cluster,
            "--zone", "europe-west1-b",
            "--project", project
        ], check=True)
        print(f"Switched to K8s cluster: {cluster}")

def main(goal: str | None, project: str | None = None, cluster: str | None = None, interactive: bool = False, resume_files: List[str] | None = None) -> None:
    """Main function to run the Kubernetes ReAct AI agent using DSPy."""
    _print_tool_availability_summary()
    log_filename = setup_logging()
    setup_gcp_context(project, cluster)

    

    # Load history if requested
    history: List[HistoryItem] = []
    if resume_files:
        history = load_history_from_files(resume_files)
        # If resuming without a specific new mission, we MUST go into interactive mode
        if not goal:
            interactive = True

    OPS_RESOLVER_INSTRUCTIONS = f"""
You are a DevOps expert agent.
Your task is to use the provided tools to analyze the cluster and logs based on the user's request.

Think about what commands you need to run. After executing a command, observe the output and decide on the next step.
When you have gathered enough information to answer the user's request, provide a final, comprehensive answer.
Start with a short conclusion on the most critical information you have gathered.
After that, provide a detailed answer to the user's request.

The current date and time is {datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")}.
    """
    signature = OpsResolverSignature.with_instructions(OPS_RESOLVER_INSTRUCTIONS)
    tools = [
        get_kubectl_shell_tool(),
        get_gcloud_logging_read_command_tool(),
        get_opsgenie_fetch_alerts_tool(),
        get_opsgenie_fetch_single_alert_tool(),
        get_opsgenie_update_alert_tool(),
    ]
    agent = dspy.ReAct(tools=tools, signature=signature)

    current_goal = goal
    while True:
        # If we have no goal yet (e.g. just resumed), ask for one
        if not current_goal:
            try:
                current_goal = input("\n>>> Mission (or 'exit' to quit): ").strip()
                if not current_goal or current_goal.lower() in ["exit", "quit", "q"]:
                    break
            except (EOFError, KeyboardInterrupt):
                break

        logging.info(f"Goal: {current_goal}\n")
        print(f"\n>>> Mission: {current_goal}")

        # Run the agent
        processing_start_time = datetime.now()
        tracked_usage_metadata = None
        try:
            response = agent(history=history, question=current_goal)
            tracked_usage_metadata = response.get_lm_usage()

            # Extract the final answer
            final_answer = response.answer
        except Exception as e:
            error_msg = f"Error running agent: {str(e)}"
            final_answer = error_msg
            logging.error(error_msg)
            print(error_msg)

        processing_end_time = datetime.now()
        processing_duration_seconds = (processing_end_time - processing_start_time).total_seconds()
        logging.info(f"\n\nProcessing duration: {processing_duration_seconds} seconds")

        # The final output is printed to the console
        logging.info(f"\n\nFull LM History:\n{str(gemini.history)}")

        tracked_usage_output = json.dumps(tracked_usage_metadata, indent=2) if tracked_usage_metadata else "No token usage metadata available"
        logging.info(f"\n\nToken usage:\n{tracked_usage_output}")
        logging.info(f"\n\nOutcome:\n{final_answer}")

        final_answer_output_md = f"""
# Mission to accomplish

{current_goal}

# Outcome

{final_answer}

# Metadata
Processing duration: {processing_duration_seconds:.2f} seconds

Token usage:
```json
{tracked_usage_output}
```
"""
        # Save each turn to a separate file, indexing based on history length
        answer_file = log_filename.replace(".log", f".{len(history)}.final_answer.md")
        with open(answer_file, "w") as f:
            f.write(final_answer_output_md)

        # Add to history for context in next turn
        history.append(HistoryItem(question=current_goal, answer=final_answer))

        if not interactive:
            print(f"\nFull conversation history logged to: {log_filename}")
            break

        try:
            current_goal = input("\n>>> Follow-up question (or 'exit' to quit): ").strip()
            if not current_goal or current_goal.lower() in ["exit", "quit", "q"]:
                print(f"\nFull conversation history logged to: {log_filename}")
                break
        except (EOFError, KeyboardInterrupt):
            print(f"\nFull conversation history logged to: {log_filename}")
            break


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Kubernetes ReAct AI agent using DSPy")
    parser.add_argument("-p", "--project", type=str, help="GCP project to use")
    parser.add_argument("-c", "--cluster", type=str, help="K8s cluster to use (requires -p)")
    parser.add_argument("-a", "--all", type=str, dest="all_value", help="Shorthand: set both project and cluster to this value")
    parser.add_argument("-m", "--mission", type=str, help="Override the default goal/mission for the agent")
    parser.add_argument("-i", "--interactive", action="store_true", help="Run in interactive mode to allow follow-up questions")
    parser.add_argument("-r", "--resume", nargs="+", help="Resume from previous final_answer.md files")
    args = parser.parse_args()

    # Resolve project and cluster from arguments
    project = args.all_value if args.all_value else args.project
    cluster = args.all_value if args.all_value else args.cluster

    # Validation: -a is mutually exclusive with -p and -c
    if args.all_value and (args.project or args.cluster):
        parser.error("-a/--all cannot be combined with -p/--project or -c/--cluster")

    # Validation: at least one flag required
    if not project and not cluster:
        parser.error("At least one of -p/--project, -c/--cluster, or -a/--all is required")

    # Validation: -c requires -p
    if cluster and not project:
        parser.error("-c/--cluster requires -p/--project to be specified")

    # Determine the goal (None is allowed if resuming)
    goal = args.mission
    if not goal and not args.resume:
        goal = "What are the max allowed pods per node-pool in the cluster?"

    main(goal, project, cluster, interactive=args.interactive, resume_files=args.resume)
