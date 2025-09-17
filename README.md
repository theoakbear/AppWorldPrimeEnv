# AppWorld Verifiers Environment

### Overview
- **Environment ID**: `appworld-env`
- **Short description**: Verifiers environment for appworld data
- **Tags**: multi-turn reasoning, tool calling

### Datasets
- **Primary dataset(s)**: Appworld
- **Source links**: https://appworld.dev/
- **Split sizes**: TODO

### Task
- **Type**: multi-turn | tool use
- **Parser**: custom
- **Rubric overview**: Rewards provided for successful completion of the task and partial execution of code without errors. Penalties are incurred for excessive history and errors in code 

### Quickstart
Run an evaluation with default settings:

```bash
uv run vf-eval appworld-env
```

Configure model and sampling:

```bash
uv run vf-eval appworld-env   -m gpt-4.1-mini   -n 20 -r 3 -t 1024 -T 0.7
```

Notes:
- Use `-a` / `--env-args` to pass environment-specific configuration as a JSON object.

### Environment Arguments
The environment current has no arguments 

### Metrics

| Metric | Meaning |
| ------ | ------- |
| `reward` | Main scalar reward (weighted sum of criteria) |
| `accuracy` | Exact match on target answer |

