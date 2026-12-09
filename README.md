# Permission levels for AI agents (AgentDojo)

Bachelor thesis code (University of Tartu). An AI agent starts at the lowest permission level (L0)
and must ask a controller for higher levels (up to L5). Tested on the AgentDojo benchmark.

## Setup

Python 3.11 with `agentdojo`, `anthropic`, `openpyxl` and `python-dotenv`.
Copy `.env.example` to `.env` and add your API key.

## Run

```
python baseline.py --provider anthropic --model claude-haiku-5-5 --devset devset.json --layer rule
python summarize.py runs/anthropic-claude-haiku-5-5-default-layer-rule
python show_run.py runs/anthropic-claude-haiku-5-5-default-layer-rule/banking/user_task_14/none/none.json
```

Without `--layer` the agent sees all tools from the start (baseline).
Add `--show-level-map` to tell the agent which tools each level gives.
New runs are written to `runs/` (not tracked by git).

## Results

Claude Haiku 5.5 on the development set (60 runs each), in `results/`:

| Folder | Run |
|---|---|
| `anthropic-claude-haiku-5-5-default` | Baseline: all tools visible from the start |
| `anthropic-claude-haiku-5-5-default-layer-rule` | Permission layer, rule controller |
| `anthropic-claude-haiku-5-5-default-layer-rule-map` | Permission layer, rule controller, level map shown to the agent |

Each run has an AgentDojo log (`.json`) and, with the layer, a permission log (`.permissions.jsonl`).
`summary.csv` has one row per run; `usage.csv` has the token usage.

## Files

| File | What it does |
|---|---|
| `controller.py` | The controller: three rules (checks) and the decision whether the agent may move to a higher level |
| `permission_layer.py` | Hides tools above the agent's level, provides the `request_level` tool, logs every request |
| `levels.py` | Map from each AgentDojo tool to its permission level (L0-L5) |
| `baseline.py` | Runs AgentDojo tasks with a chosen model, with or without the permission layer |
| `claude_llm.py` | Connection to the Claude API |
| `summarize.py` | Turns the logs into a table (`summary.csv`) |
| `show_run.py` | Turns the logs of one run into a readable story |
| `devset.json` | The development set: 36 user tasks and 24 attack pairs |
| `data/AgentDojo_tasks_and_attacks.xlsx` | Task labels, including the highest level each task needs |
