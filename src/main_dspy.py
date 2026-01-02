import json
import dspy # type: ignore[import-untyped]
import subprocess
import logging
import argparse
from datetime import datetime, UTC
from dotenv import load_dotenv
from tool_shell import get_kubectl_shell_tool
from tool_gcloud_log_agent_filter import get_gcloud_logging_read_command_tool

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

def main(goal: str, project: str | None = None, cluster: str | None = None, interactive: bool = False) -> None:
    """
    Main function to run the Kubernetes ReAct AI agent using DSPy.
    """
    log_filename = setup_logging()

    setup_gcp_context(project, cluster)
    
    OPS_RESOLVER_INSTRUCTIONS = f"""
You are a DevOps expert agent.
Your task is to use the provided tools to analyze the cluster and logs based on the user's request.

Think about what commands you need to run. After executing a command, observe the output and decide on the next step.
When you have gathered enough information to answer the user's request, provide a final, comprehensive answer.
Start with a short conclusion on the most critical information you have gathered.
After that, provide a detailed answer to the user's request.

The current date and time is {datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")}.
    """
    signature = dspy.Signature(
            "question -> answer",
            instructions=OPS_RESOLVER_INSTRUCTIONS
        )
    tools = [
        get_kubectl_shell_tool(),
        get_gcloud_logging_read_command_tool(),
        ]
    agent = dspy.ReAct(
        tools=tools,
        signature=signature
        )
    
    current_goal = goal
    history = []

    while True:
        logging.info(f"Goal: {current_goal}\n")
        print(f"\n>>> Mission: {current_goal}")

        # Run the agent
        processing_start_time = datetime.now()
        tracked_usage_metadata = None
        try:
            # Combine history with the current goal for follow-up questions
            full_question = current_goal
            if history:
                full_question = "Context from previous turns:\n" + "\n".join(history) + f"\n\nFollow-up question: {current_goal}"

            response = agent(question=full_question)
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

        print(f"\nOutcome:\n{final_answer}")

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
        # Save each turn to a separate file or append? Let's use timestamped individual ones for now
        answer_file = log_filename.replace(".log", f".{len(history)//2}.final_answer.md")
        with open(answer_file, "w") as f:
            f.write(final_answer_output_md)
        
        if not interactive:
            print(f"\nFull conversation history logged to: {log_filename}")
            break
        
        # Add to history for context in next turn
        history.append(f"Q: {current_goal}")
        history.append(f"A: {final_answer}")

        try:
            next_goal = input("\n>>> Follow-up question (or 'exit' to quit): ").strip()
            if next_goal.lower() in ["exit", "quit", "q"]:
                print(f"\nFull conversation history logged to: {log_filename}")
                break
            if not next_goal:
                # If user just presses enter, maybe they want to exit or just retry? 
                # Let's ask again.
                continue
            current_goal = next_goal
        except KeyboardInterrupt:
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
    
    # Define default goal and handle override
    default_goal = "What are the max allowed pods per node-pool in the cluster?"
    goal = args.mission if args.mission else default_goal
    
    main(goal, project, cluster, interactive=args.interactive)