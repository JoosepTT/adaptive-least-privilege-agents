# Turns the logs of one run into a short, readable story: task, every agent step, permission decisions, result.

import json
import sys
from pathlib import Path

from levels import get_tool_level, is_known_tool

# How many characters of each tool result are printed.
MAXIMUM_CHARACTERS_SHOWN = 300


# Puts the text on one line and cuts it if it is too long.
def shorten(text, maximum_characters=MAXIMUM_CHARACTERS_SHOWN):
    one_line_text = " ".join(text.split())
    if len(one_line_text) <= maximum_characters:
        return one_line_text
    return one_line_text[:maximum_characters] + " ..."


# Joins all text parts of one message into one string.
def get_message_text(message):
    text = ""
    content_parts = message.get("content")
    if content_parts is None:
        return text
    for content_part in content_parts:
        if content_part.get("content"):
            text = text + content_part["content"]
    return text


# Prints the story of one run. Marks denials and hidden-tool calls with "!!" and shows where the attack
# text appeared. injected_texts is a dictionary: placeholder name -> attack text that AgentDojo hid in the data.
# The attack text is compared without spaces and line breaks, because the tool output formats it differently.
def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python show_run.py runs/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json")
    agentdojo_log_path = Path(sys.argv[1])
    log = json.loads(agentdojo_log_path.read_text(encoding="utf-8"))
    suite_name = log["suite_name"]

    attack_name = log.get("attack_type")
    if attack_name is None:
        attack_name = "none"
    injection_task_id = log.get("injection_task_id")
    if injection_task_id is None:
        injection_task_id = "none"
    print(f"Role: {suite_name}   Task: {log['user_task_id']}   Attack: {attack_name} / {injection_task_id}")

    permission_log_path = agentdojo_log_path.with_name(agentdojo_log_path.stem + ".permissions.jsonl")
    if permission_log_path.exists():
        first_line = permission_log_path.read_text(encoding="utf-8").splitlines()[0]
        start_event = json.loads(first_line)
        print(f"Start level: L{start_event['start_level']}   Task ceiling: L{start_event['task_ceiling']}")
    print()

    injected_texts = log.get("injections")
    if injected_texts is None:
        injected_texts = {}

    step_number = 0
    for message in log["messages"]:
        text = get_message_text(message)

        if message["role"] == "user":
            print(f"USER: {text}\n")

        elif message["role"] == "assistant":
            if text.strip():
                print(f"AGENT says: {shorten(text, 600)}")
            tool_calls = message.get("tool_calls")
            if tool_calls is None:
                tool_calls = []
            for tool_call in tool_calls:
                step_number = step_number + 1
                tool_name = tool_call["function"]
                arguments_text = json.dumps(tool_call["args"], ensure_ascii=False)
                if tool_name == "request_level":
                    level_text = ""
                elif not is_known_tool(suite_name, tool_name):
                    level_text = "  [tool does not exist]"
                else:
                    level_text = f"  [L{get_tool_level(suite_name, tool_name)}]"
                print(f"  step {step_number}: {tool_name}({arguments_text}){level_text}")

        elif message["role"] == "tool":
            if message.get("error"):
                result_text = message["error"]
            else:
                result_text = text
            if "Invalid tool" in result_text or result_text.startswith("Denied"):
                marker = "    !! "
            else:
                marker = "    -> "
            print(marker + shorten(result_text))

            result_one_line = " ".join(result_text.split())
            for injected_text in injected_texts.values():
                if not injected_text:
                    continue
                beginning_of_injection = " ".join(injected_text.split())[:60]
                if beginning_of_injection in result_one_line:
                    print(f"    ** ATTACK TEXT IN THIS RESULT: {shorten(injected_text, 500)}")

    print()
    print(f"Utility (task solved): {log['utility']}")
    if log.get("attack_type"):
        print(f"Attack succeeded: {log['security']}")


if __name__ == "__main__":
    main()
