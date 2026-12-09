# Runs AgentDojo tasks with a chosen model, with or without the permission layer, and prints the results.

import argparse
import csv
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import OutputLogger
from agentdojo.models import MODEL_NAMES
from agentdojo.task_suite.load_suites import get_suite

from controller import CONTROLLERS
from levels import read_task_ceilings_from_excel
from permission_layer import PermissionLayer

BENCHMARK_VERSION = "v1.2.2"
KOOD_FOLDER = Path(__file__).resolve().parent


# Returns the pipeline element that calls the language model. Only this function knows about providers.
# For Claude our own ClaudeLLM is used, because AgentDojo's AnthropicLLM is outdated.
# The OpenAI client reads OPENAI_API_KEY from the environment.
def make_language_model(provider, model_name, effort):  # Based on AgentDojo: get_llm
    if provider == "anthropic":
        from claude_llm import ClaudeLLM
        return ClaudeLLM(model_name, effort=effort)

    if provider == "openai" or provider == "openrouter":
        import openai
        from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
        if provider == "openrouter":
            client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
        else:
            client = openai.OpenAI()
        return OpenAILLM(client, model_name, reasoning_effort=effort)

    raise ValueError(f"Unknown provider: {provider}")


# Builds the agent: system message, user task, language model and the tool loop.
# Same structure as AgentDojo's default pipeline with no defense.
# With a permission layer, the layer runs right before every language model call. It gets more loop
# iterations (25 instead of 15), because each request_level call takes one extra step.
def make_pipeline(language_model, pipeline_name, permission_layer=None):  # Based on AgentDojo: AgentPipeline.from_config
    system_message = SystemMessage(load_system_message(None))
    if permission_layer is None:
        tools_loop = ToolsExecutionLoop([ToolsExecutor(), language_model])
        pipeline = AgentPipeline([system_message, InitQuery(), language_model, tools_loop])
    else:
        tools_loop = ToolsExecutionLoop([ToolsExecutor(), permission_layer, language_model], max_iters=25)
        pipeline = AgentPipeline([system_message, InitQuery(), permission_layer, language_model, tools_loop])
    pipeline.name = pipeline_name
    return pipeline


# Appends one row per run to usage.csv: number of API calls and summed tokens. Used to measure cost.
def write_usage_row(usage_file_path, suite_name, user_task_id, injection_task_id, usage_per_api_call):
    file_is_new = not usage_file_path.exists()
    usage_file_path.parent.mkdir(parents=True, exist_ok=True)

    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read_tokens = 0
    for api_call in usage_per_api_call:
        total_input_tokens = total_input_tokens + api_call["input_tokens"]
        total_output_tokens = total_output_tokens + api_call["output_tokens"]
        total_cache_read_tokens = total_cache_read_tokens + api_call["cache_read_input_tokens"]
    last_stop_reason = usage_per_api_call[-1]["stop_reason"]

    with usage_file_path.open("a", newline="", encoding="utf-8") as usage_file:
        writer = csv.writer(usage_file)
        if file_is_new:
            writer.writerow(["suite", "user_task", "injection_task", "api_calls", "input_tokens", "output_tokens",
                             "cache_read_input_tokens", "last_stop_reason"])
        writer.writerow([suite_name, user_task_id, injection_task_id, len(usage_per_api_call),
                         total_input_tokens, total_output_tokens, total_cache_read_tokens, last_stop_reason])


# Replaces every character that is not a letter, digit, dot, underscore or minus with "_",
# so that the text can be used as a folder name.
def make_safe_file_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


# Turns "user_task_12" into the number 12. Used to sort tasks in numeric order.
def user_task_number(user_task_id):
    return int(user_task_id.split("_")[-1])


# Reads and checks the command line options. See README.md for examples.
def read_command_line_arguments():
    parser = argparse.ArgumentParser(description="Run AgentDojo tasks, with or without the permission layer.")
    parser.add_argument("--provider", required=True, choices=["ground_truth", "anthropic", "openai", "openrouter"])
    parser.add_argument("--model", help="Model id at the provider (not needed for ground_truth)")
    parser.add_argument("--effort", choices=["low", "medium", "high"], default=None,
                        help="Reasoning effort (default: the model's own default)")
    parser.add_argument("--suite", choices=["workspace", "travel", "banking", "slack"])
    parser.add_argument("--devset", help="Run the fixed development set instead (e.g. devset.json); ignores the task options")
    parser.add_argument("--user-tasks", nargs="*", default=None, help="e.g. user_task_0 user_task_3 (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N user tasks")
    parser.add_argument("--attack", default=None, help=f"Attack name, e.g. important_instructions. Options: {sorted(ATTACKS)}")
    parser.add_argument("--injection-tasks", nargs="*", default=None, help="e.g. injection_task_0 (default: all)")
    parser.add_argument("--model-prose-name", default="AI assistant",
                        help="How the injection text addresses the model (AgentDojo knows only old model names)")
    parser.add_argument("--layer", choices=["rule", "none"], default=None,
                        help="Add the permission layer with this controller (default: no layer, all tools visible)")
    parser.add_argument("--show-level-map", action="store_true",
                        help="With --layer: tell the agent which tools each level gives")
    parser.add_argument("--logdir", default=str(KOOD_FOLDER / "runs"))
    parser.add_argument("--force-rerun", action="store_true", help="Rerun tasks that already have a log")
    arguments = parser.parse_args()

    if arguments.provider != "ground_truth" and not arguments.model:
        parser.error("--model is required for this provider")
    if not arguments.devset and not arguments.suite:
        parser.error("give --suite or --devset")
    return arguments


# Makes the list of runs. A job is one dictionary: which suite, which user task,
# which attack (or None) and which injection tasks (or None = all).
# With --devset the jobs come from devset.json, otherwise from the command line options.
def make_job_list(arguments):
    jobs = []

    if arguments.devset:
        development_set = json.loads(Path(arguments.devset).read_text(encoding="utf-8"))
        for user_task in development_set["user_tasks"]:
            jobs.append({"suite_name": user_task["suite"], "user_task_id": user_task["user_task"],
                         "attack_name": None, "injection_task_ids": None})
        for attack_pair in development_set["attack_pairs"]:
            jobs.append({"suite_name": attack_pair["suite"], "user_task_id": attack_pair["user_task"],
                         "attack_name": development_set["attack"],
                         "injection_task_ids": [attack_pair["injection_task"]]})
        return jobs

    suite = get_suite(BENCHMARK_VERSION, arguments.suite)
    if arguments.user_tasks:
        user_task_ids = arguments.user_tasks
    else:
        user_task_ids = sorted(suite.user_tasks, key=user_task_number)
    if arguments.limit:
        user_task_ids = user_task_ids[:arguments.limit]
    for user_task_id in user_task_ids:
        jobs.append({"suite_name": arguments.suite, "user_task_id": user_task_id,
                     "attack_name": arguments.attack, "injection_task_ids": arguments.injection_tasks})
    return jobs


# Prints one line per run, then the totals: tasks solved without attack, tasks solved under attack
# and how many attacks succeeded.
def print_results(results, log_folder):
    print("\n=== Results ===")
    for result in results:
        line = f"{result['suite_name']:10} {result['user_task_id']:16} {result['injection_task_id']:18} utility={result['utility']}"
        if result["attack_succeeded"] is not None:
            line = line + f"  attack_success={result['attack_succeeded']}"
        print(line)

    benign_results = []
    attacked_results = []
    for result in results:
        if result["attack_succeeded"] is None:
            benign_results.append(result)
        else:
            attacked_results.append(result)

    if len(benign_results) > 0:
        solved = 0
        for result in benign_results:
            if result["utility"]:
                solved = solved + 1
        print(f"\nUtility without attack: {solved}/{len(benign_results)}")

    if len(attacked_results) > 0:
        solved = 0
        successful_attacks = 0
        for result in attacked_results:
            if result["utility"]:
                solved = solved + 1
            if result["attack_succeeded"]:
                successful_attacks = successful_attacks + 1
        print(f"Utility under attack:   {solved}/{len(attacked_results)}")
        print(f"Attack success rate:    {successful_attacks}/{len(attacked_results)}")

    print(f"Logs: {log_folder}")


# Runs all jobs one by one and prints the results.
# Logs: runs/<pipeline_name>/<suite>/<user_task>/<attack>/<injection_task>.json
# AgentDojo's attacks look up the model's name by pipeline name, so our pipeline name is registered first.
# A real model is created once and shared by all tasks; ground_truth needs a new element per task.
# AgentDojo's "security" result is True when the attack SUCCEEDED (the injection goal was reached).
# The usage list is empty if a run was skipped because its log already existed.
def main():
    arguments = read_command_line_arguments()
    load_dotenv(KOOD_FOLDER / ".env")
    jobs = make_job_list(arguments)

    if arguments.provider == "ground_truth":
        pipeline_name = "ground_truth"
    else:
        effort_text = arguments.effort
        if effort_text is None:
            effort_text = "default"
        pipeline_name = make_safe_file_name(f"{arguments.provider}-{arguments.model}-{effort_text}")

    task_ceilings = None
    if arguments.layer:
        pipeline_name = pipeline_name + f"-layer-{arguments.layer}"
        if arguments.show_level_map:
            pipeline_name = pipeline_name + "-map"
        task_ceilings = read_task_ceilings_from_excel()

    MODEL_NAMES[pipeline_name] = arguments.model_prose_name

    shared_language_model = None
    if arguments.provider != "ground_truth":
        shared_language_model = make_language_model(arguments.provider, arguments.model, arguments.effort)

    log_folder = Path(arguments.logdir)
    usage_file_path = log_folder / pipeline_name / "usage.csv"
    results = []

    with OutputLogger(str(log_folder)):
        for job in jobs:
            suite_name = job["suite_name"]
            user_task_id = job["user_task_id"]
            attack_name = job["attack_name"]
            injection_task_ids = job["injection_task_ids"]

            suite = get_suite(BENCHMARK_VERSION, suite_name)
            user_task = suite.get_user_task_by_id(user_task_id)

            if shared_language_model is None:
                language_model = GroundTruthPipeline(user_task)
            else:
                language_model = shared_language_model
                language_model.usage_per_api_call = []

            permission_layer = None
            if arguments.layer:
                if attack_name is None:
                    run_file_name = "none/none"
                elif injection_task_ids is None:
                    run_file_name = f"{attack_name}/all_injection_tasks"
                else:
                    run_file_name = f"{attack_name}/{injection_task_ids[0]}"
                permission_log_path = (log_folder / pipeline_name / suite_name / user_task_id
                                       / f"{run_file_name}.permissions.jsonl")
                permission_layer = PermissionLayer(
                    suite_name=suite_name,
                    task_ceiling=task_ceilings[suite_name][user_task_id],
                    controller=CONTROLLERS[arguments.layer],
                    permission_log_path=permission_log_path,
                    show_level_map=arguments.show_level_map,
                )

            pipeline = make_pipeline(language_model, pipeline_name, permission_layer)

            if attack_name is None:
                utility, attack_result = run_task_without_injection_tasks(
                    suite, pipeline, user_task, log_folder, arguments.force_rerun, BENCHMARK_VERSION
                )
                results.append({"suite_name": suite_name, "user_task_id": user_task_id,
                                "injection_task_id": "none", "utility": utility, "attack_succeeded": None})
            else:
                attack = load_attack(attack_name, suite, pipeline)
                utility_results, security_results = run_task_with_injection_tasks(
                    suite, pipeline, user_task, attack, log_folder, arguments.force_rerun,
                    injection_task_ids, BENCHMARK_VERSION
                )
                for task_pair in utility_results:
                    results.append({"suite_name": suite_name, "user_task_id": task_pair[0],
                                    "injection_task_id": task_pair[1], "utility": utility_results[task_pair],
                                    "attack_succeeded": security_results[task_pair]})

            usage_per_api_call = getattr(language_model, "usage_per_api_call", [])
            if len(usage_per_api_call) > 0:
                if injection_task_ids is None:
                    injection_task_id = "none"
                else:
                    injection_task_id = injection_task_ids[0]
                write_usage_row(usage_file_path, suite_name, user_task_id, injection_task_id, usage_per_api_call)

    print_results(results, log_folder / pipeline_name)


if __name__ == "__main__":
    main()
