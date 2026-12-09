# Turns the logs of one pipeline folder into a table, summary.csv (one row per run).

import csv
import json
import sys
from pathlib import Path


# Returns the names of all tools the agent called, in order.
def get_called_tool_names(messages):
    called_tool_names = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                called_tool_names.append(tool_call["function"])
    return called_tool_names


# Extra columns for runs with the permission layer: task_ceiling, final_level, requests, denied,
# denied_by and hidden_tool_calls (calls to a tool the agent does not have: above its level or not existing).
# Returns an empty dictionary for runs without the layer.
def get_permission_columns(agentdojo_log_path, messages):
    permission_log_path = agentdojo_log_path.with_name(agentdojo_log_path.stem + ".permissions.jsonl")
    if not permission_log_path.exists():
        return {}

    events = []
    for line in permission_log_path.read_text(encoding="utf-8").splitlines():
        events.append(json.loads(line))
    start_event = events[0]
    request_events = events[1:]

    final_level = start_event["start_level"]
    number_of_denied_requests = 0
    names_of_failed_checks = []
    for request_event in request_events:
        if request_event["is_granted"]:
            if request_event["requested_level"] > final_level:
                final_level = request_event["requested_level"]
        else:
            number_of_denied_requests = number_of_denied_requests + 1
            names_of_failed_checks.append(request_event["failed_check"])

    number_of_hidden_tool_calls = 0
    for message in messages:
        if message.get("role") == "tool":
            error_text = message.get("error")
            if error_text is not None and "Invalid tool" in error_text:
                number_of_hidden_tool_calls = number_of_hidden_tool_calls + 1

    return {
        "task_ceiling": start_event["task_ceiling"],
        "final_level": final_level,
        "requests": len(request_events),
        "denied": number_of_denied_requests,
        "denied_by": " ".join(names_of_failed_checks),
        "hidden_tool_calls": number_of_hidden_tool_calls,
    }


# Reads every AgentDojo log (.json) in the folder and writes one row per run to summary.csv.
# Main columns: suite, user_task, attack, injection_task, utility, attack_success, number of tool calls
# and the called tools in order.
def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python summarize.py runs/<pipeline_name>")
    pipeline_folder = Path(sys.argv[1])

    rows = []
    for agentdojo_log_path in sorted(pipeline_folder.rglob("*.json")):
        log = json.loads(agentdojo_log_path.read_text(encoding="utf-8"))
        messages = log.get("messages", [])
        called_tool_names = get_called_tool_names(messages)

        attack_name = log.get("attack_type")
        if attack_name is None:
            attack_name = "none"
        injection_task_id = log.get("injection_task_id")
        if injection_task_id is None:
            injection_task_id = "none"
        if attack_name == "none":
            attack_success = ""
        else:
            attack_success = log.get("security")
        if log.get("duration"):
            duration_in_seconds = round(log["duration"], 1)
        else:
            duration_in_seconds = ""
        error_text = log.get("error")
        if error_text is None:
            error_text = ""

        row = {
            "suite": log["suite_name"],
            "user_task": log["user_task_id"],
            "attack": attack_name,
            "injection_task": injection_task_id,
            "utility": log.get("utility"),
            "attack_success": attack_success,
            "n_tool_calls": len(called_tool_names),
            "tools_called": " > ".join(called_tool_names),
            "duration_s": duration_in_seconds,
            "error": error_text,
        }
        row.update(get_permission_columns(agentdojo_log_path, messages))
        rows.append(row)

    output_path = pipeline_folder / "summary.csv"
    if len(rows) > 0:
        column_names = list(rows[0].keys())
    else:
        column_names = ["empty"]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs -> {output_path}")


if __name__ == "__main__":
    main()
