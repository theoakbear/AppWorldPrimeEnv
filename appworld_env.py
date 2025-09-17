"""
Tool-only AppWorld environment for multi-turn, long-horizon reasoning.

Design decisions:
- Agents MAY NOT execute arbitrary code. Any code block is treated as internal
  scratchpad and will NOT be executed by the environment.
- Agents MUST invoke AppWorld only via structured tool calls of the form:
    <tool name="app.api">{"param": "value"}</tool>
  The JSON inside the tag is parsed and passed directly to the AppWorld api
  (world.apis.app.api(**params)).
- After every tool call the environment runs world.evaluate() and returns
  the evaluation object in the observation so the agent gets verified feedback.
- The environment stores persistent "workflow memory" and an "action history"
  to force agents to plan and remember earlier choices across many turns.
"""

SYSTEM_PROMPT = """
I am your supervisor and you are a super intelligent AI Assistant whose job is to achieve my day-to-day tasks completely autonomously.

To do this, you will need to interact with app/s (e.g., spotify, venmo, etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code and the environment will execute it and show you the result, based on which, you will write python code for the next step and so on, until you've achieved the goal. This environment will let you interact with app/s using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.
print(apis.api_docs.show_app_descriptions())

# To get the list of apis under any app listed above, e.g. supervisor
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

# To get the specification of a particular api, e.g. supervisor app's show_account_passwords
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that the environment will execute, to solve the task.

**Key instructions and disclaimers**:

1. The email addresses, access tokens and variables (e.g. spotify_password) in the example above were only for demonstration. Obtain the correct information by calling relevant APIs yourself.
2. Only generate valid code blocks, i.e., do not put them in ```...``` or add any extra formatting. Any thoughts should be put as code comments.
3. You can use the variables from the previous code blocks in the subsequent code blocks.
4. Write small chunks of code and only one chunk of code in every step. Make sure everything is working correctly before making any irreversible change.
5. The provided Python environment has access to its standard library. But modules and functions that have a risk of affecting the underlying OS, file system or process are disabled. You will get an error if do call them.
6. Any reference to a file system in the task instructions means the file system *app*, operable via given APIs, and not the actual file system the code is running on. So do not write code making calls to os-level modules and functions.
7. To interact with apps, only use the provided APIs, and not the corresponding Python packages. E.g., do NOT use `spotipy` for Spotify. Remember, the environment only has the standard library.
8. The provided API documentation has both the input arguments and the output JSON schemas. All calls to APIs and parsing its outputs must be as per this documentation.
9. For APIs that return results in "pages", make sure to consider all pages.
10. To obtain current date or time, use Python functions like `datetime.now()` or obtain it from the phone app. Do not rely on your existing knowledge of what the current date or time is.
11. For all temporal requests, use proper time boundaries, e.g., if I ask for something that happened yesterday, make sure to consider the time between 00:00:00 and 23:59:59. All requests are concerning a single, default (no) time zone.
12. Any reference to my friends, family or any other person or relation refers to the people in my phone's contacts list.
13. All my personal information, and information about my app account credentials, physical addresses and owned payment cards are stored in the "supervisor" app. You can access them via the APIs provided by the supervisor app.
14. Once you have completed the task, call `apis.supervisor.complete_task()`. If the task asks for some information, return it as the answer argument, i.e. call `apis.supervisor.complete_task(answer=<answer>)`. For tasks that do not require an answer, just skip the answer argument or pass it as None.
15. The answers, when given, should be just entity or number, not full sentences, e.g., `answer=10` for "How many songs are in the Spotify queue?". When an answer is a number, it should be in numbers, not in words, e.g., "10" and not "ten".
16. You can also pass `status="fail"` in the complete_task API if you are sure you cannot solve it and want to exit.
17. You must make all decisions completely autonomously and not ask for any clarifications or confirmations from me or anyone else.
18. Always prefer calling tools that achieve the same functionality intead of executing code.
"""


import json
import textwrap
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import verifiers as vf
from appworld import AppWorld, load_task_ids
from verifiers.types import ChatMessage, Messages, State

# --- Helper: AppWorld tool wrapper (no code execution allowed) --- #

class AppWorldTool:
    """
    Thin wrapper for a single AppWorld functional API (apis.<app>.<api>).
    It calls the in-process AppWorld object's apis attribute, not world.execute.
    """
    def __init__(self, world: Any, app_name: str, api_name: str, doc: Optional[str] = None):
        self.world = world
        self.app_name = app_name
        self.api_name = api_name
        self.name = f"{app_name}.{api_name}"
        self.doc = doc

    def __call__(self, world, variable, params: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        params = params or {}
        # Access the functional apis object: world.apis.<app>.<api>(**params)
        param_str = ", ".join([f"{k}={v}" for k,v in params.items()])
        world.execute(f"{variable} = apis.{self.name}({param_str})")
        return api_func(**params)

# --- Helper: build toolset by introspecting world.apis --- #

class AppWorldToolset:
    """
    Discover tools from world.apis and expose:
      - tools: dict[str, AppWorldTool]
    """
    def __init__(self, world: Any):
        self.tools: Dict[str, AppWorldTool] = {}
        self._discover_tools(world)

    def _discover_tools(self, world):
        apps = world.execute("print(apis.api_docs.show_app_descriptions())")
        for app_name in json.loads(apps):
            apis = world.execute(f"print(apis.api_docs.show_api_descriptions(app_name='{app_name}'))")
            for api_name in json.loads(apis)
                tool_name = f"{app_name}.{api_name}"
                tool_doc = f"print(apis.api_docs.show_api_doc(app_name='{app_name}', api_name='{api_name}'))"
                self.tools[tool_name] = AppWorldTool(self.world, app_name, api_name, tool_doc)

    def list_tools(self) -> List[str]:
        return list(self.tools.keys())

    def get_tool(self, name: str) -> Optional[AppWorldTool]:
        return self.tools.get(name)

# --- Strict parser: only accept <tool name="...">JSON</tool> tags --- #

TOOL_TAG_RE = re.compile(
    r'<tool\s+name\s*=\s*"(?P<name>[^"]+)"\s*>(?P<payload>.*?)</tool>',
    flags=re.DOTALL | re.IGNORECASE
)

def parse_tool_tag(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Parse the strict <tool name="app.api">...json...</tool> format.
    Returns (tool_name, params_dict) or None if no valid tag present.
    If there are multiple tags it returns the FIRST one.
    """
    if not text:
        return None
    m = TOOL_TAG_RE.search(text)
    if not m:
        return None
    name = m.group("name").strip()
    payload = m.group("payload").strip()
    if not payload:
        params = {}
    else:
        try:
            params = json.loads(payload)
            if not isinstance(params, dict):
                # enforce JSON object
                return None
        except json.JSONDecodeError:
            return None
    return name, params

# --- Environment: tool-only, multi-turn, long-horizon friendly --- #

class AppWorldToolOnlyEnv(vf.MultiTurnEnv):
    """
    Verifiers MultiTurnEnv that enforces tool-only interactions for AppWorld.
    """

    def __init__(self,
                 dataset=None,
                 eval_dataset=None,
                 raise_on_error: bool = False,
                 planning_credit_enabled: bool = True,
                 max_plan_length_credit: int = 5,
                 **kwargs):

        self.tools = AppWorldToolset(self.world)

        rubric = self._make_rubric()
        super().__init__(dataset=dataset, eval_dataset=eval_dataset, rubric=rubric, system_prompt=SYSTEM_PROMPT, **kwargs)

    # ---- Enforce: code blocks not executed ----
    @staticmethod
    def _extract_code_blocks(text: str) -> List[str]:
        """
        Return any fenced code blocks the agent included. These will NOT be executed.
        They are recorded into state as 'scratchpads' so agents can use them for deliberation
        but must still convert reasoning into tool calls.
        """
        if not text:
            return []
        cb_re = re.compile(r'```(?:python)?\n(.*?)```', flags=re.DOTALL | re.IGNORECASE)
        return [m.group(1).strip() for m in cb_re.finditer(text)]

    # ---- Core: parse & handle a single tool call only ----
    async def env_response(self, messages: Messages, state: State, **kwargs) -> Tuple[List[ChatMessage], State]:
        """
        - Accepts the last assistant message.
        - If it contains a valid tool tag, call the tool via AppWorldTool.
        - If it contains no valid tool tag but contains code blocks, respond reminding agent to use tools.
        - Any other text (natural language thinking) should be treated as internal reasoning and no state changes occur.
        - After a successful tool call, run world.evaluate() and update state accordingly.
        """
        # find last assistant message
        last_assistant = None
        for m in reversed(messages):
            if m.get("role") == "assistant":
                last_assistant = m.get("content", "")
                break
        if last_assistant is None:
            raise ValueError("No assistant message found.")

        # record code blocks as scratch (not executed)
        code_blocks = self._extract_code_blocks(last_assistant)

        # parse tool tag (strict)
        parsed = parse_tool_tag(last_assistant)

        new_state = dict(state) if state else {}
        info = new_state.get("info", {}) or {}

        # initialize persistent structures
        info.setdefault("workflow_memory", {})        # key->value store for agent to use (agent must write via a specific tool)
        info.setdefault("subtask_stack", [])          # stack of planned subtasks (strings)
        info.setdefault("action_history", [])         # chronological list of tool calls
        info.setdefault("scratchpads", [])            # store of code blocks agent provided (NOT executed)
        info.setdefault("step_number", 0)
        info.setdefault("last_evaluation", None)
        info.setdefault("toolset", self.tools.list_tools())

        # record scratchpads if present
        if code_blocks:
            info["scratchpads"].extend(code_blocks)

        # default response if no tool call (agent just wrote reasoning)
        if parsed is None:
            # No tool tag supplied: agent provided only thinking or invalid format.
            # We DO NOT execute anything; we return an observation reminding the strict format.
            info["step_number"] += 1
            new_state["info"] = info
            observation_lines = [
                "No valid tool invocation found in your reply.",
                "STRICT TOOL FORMAT REQUIRED:",
                'Use a single <tool name="app.api">{"param": "value", ...}</tool> tag to call a tool.',
                "You may include fenced python code as a scratchpad (```python ... ```), but it will NOT be executed.",
                "",
                "Available tools (sample):",
                *[f"  - {t}" for t in self.tools.list_tools()[:50]],
                "",
                "If you intended to call a tool but got a JSON parse error, ensure your payload is valid JSON."
            ]
            # If there were code blocks, also give a gentle nudge to convert reasoning -> tools
            if code_blocks:
                observation_lines.append("")
                observation_lines.append("You included code blocks (scratchpad). Remember: convert your reasoning into tool calls; code will not run.")
            return [{"role": "user", "content": "\n".join(observation_lines)}], new_state

        # Unpack the tool invocation
        tool_name, params = parsed
        info["step_number"] += 1

        # Enforce there is only one tool call per assistant message. Already ensured by parser returning first match.
        tool = self.tools.get_tool(tool_name)
        exec_error = None
        execution_result = None
        evaluation_snapshot = None
        eval_error = None

        if tool is None:
            exec_error = f"Unknown tool '{tool_name}'. Available tools: {self.tools.list_tools()}."
            # store attempt
            info["action_history"].append({
                "step": info["step_number"],
                "tool": tool_name,
                "params": params,
                "error": exec_error
            })
            new_state["info"] = info
            if self.raise_on_error:
                raise RuntimeError(exec_error)
            observation = {
                "error": exec_error,
                "hint": "Check available tools or use the exact tool name returned by environment.info.toolset."
            }
            return [{"role": "user", "content": json.dumps(observation, indent=2)}], new_state

        # Call the tool (no code execution)
        try:
            execution_result = tool(params)
            # record successful action
            info["action_history"].append({
                "step": info["step_number"],
                "tool": tool_name,
                "params": params,
                "result": execution_result
            })
            info['task_complete'] = world.task_completed()
        except Exception as e:
            exec_error = str(e)
            info["action_history"].append({
                "step": info["step_number"],
                "tool": tool_name,
                "params": params,
                "error": exec_error
            })
            new_state["info"] = d
       
        # Save state and return observation including evaluation
        new_state["info"] = info

        # Build the user-facing observation
        obs_lines = []
        if exec_error:
            obs_lines.append("Tool execution error:")
            obs_lines.append(exec_error)
        else:
            obs_lines.append(f"Tool {tool_name} executed successfully.")
            # pretty print result (truncated)
            try:
                obs_lines.append("Execution result:")
                obs_lines.append(json.dumps(execution_result, indent=2, default=str))
            except Exception:
                obs_lines.append(str(execution_result))

        obs_lines.append("")
        if evaluation_snapshot is not None:
            obs_lines.append("AppWorld evaluation (snapshot):")
            try:
                obs_lines.append(json.dumps(evaluation_snapshot, indent=2, default=str))
            except Exception:
                obs_lines.append(str(evaluation_snapshot))
        elif eval_error:
            obs_lines.append("Evaluation failed:")
            obs_lines.append(eval_error)
        else:
            obs_lines.append("No evaluation result available after this tool call.")

        # Provide concise instructions and visible memory snapshot for long-term planning
        obs_lines.append("")
        obs_lines.append("Workflow memory keys (you can read/write via a designated tool):")
        obs_lines.append(json.dumps(list(info["workflow_memory"].keys()), indent=2))
        obs_lines.append("")
        obs_lines.append("Subtask stack (LIFO):")
        obs_lines.append(json.dumps(info["subtask_stack"], indent=2))
        obs_lines.append("")
        obs_lines.append("Next action format reminder:")
        obs_lines.append('Use exactly one <tool name="app.api">{"param": value, ...}</tool> tag in your next reply.')
        obs_lines.append("You may include fenced code as scratchpad (it will NOT run). Convert all reasoning into tool calls.")
        # include planning credit info
        if planning_credit > 0:
            obs_lines.append(f"Planning credit awarded this step: {planning_credit:.3f}")

        return [{"role": "user", "content": "\n".join(obs_lines)}], new_state

    async def is_completed(self, messages: Messages, state: State, **kwargs) -> bool:
        """
        Use the last evaluation snapshot if it contains a canonical success flag.
        Otherwise fall back to state.info.is_done (if the appworld task writes it) or max steps.
        """
        info = state.get("info", {}) if state else {}
        last_eval = info.get("task_complete")
        return last_eval

    def _make_rubric(self) -> vf.Rubric:
        """
        Rubric composed of:
          - success_reward: derived from evaluation snapshot (priority)
          - progress_reward: small credit for successful tool calls that produce evaluation
          - planning_reward: tiny credit when agent saves a multi-step plan to workflow_memory (encourages planning)
          - penalty: for tool execution errors
        """
        def success_reward(state, **kwargs):
            info = (state or {}).get("info", {}) or {}
            last_eval = info.get("last_evaluation") or {}
            if isinstance(last_eval, dict):
                # typical keys to look for
                for k in ("task_score", "score"):
                    if k in last_eval:
                        try:
                            return float(last_eval[k])
                        except Exception:
                            pass
                for k in ("is_success", "task_success", "success", "solved"):
                    if k in last_eval:
                        return 1.0 if bool(last_eval[k]) else 0.0
            return 0.0

        def progress_reward(state, **kwargs):
            info = (state or {}).get("info", {}) or {}
            hist = info.get("action_history", [])
            if not hist:
                return 0.0
            last = hist[-1]
            # small positive if last action produced an evaluation snapshot and no exec error
            if last.get("result") is not None and info.get("last_evaluation") is not None:
                return 0.03
            return 0.0

        def error_penalty(state, **kwargs):
            info = (state or {}).get("info", {}) or {}
            hist = info.get("action_history", [])
            if not hist:
                return 0.0
            last = hist[-1]
            return -0.1 if last.get("error") else 0.0

        def turn_penalty(state):
            info = (state or {}).get("info", {}) or {}
            hist = info.get("action_history", [])
            if not hist:
                return 0.0
            return len(hist) * 0.01

        return vf.Rubric(
            funcs=[success_reward, progress_reward, error_penalty, turn_penalty],
            weights=[1.0, 0.2, 0.2, 0.2]
        )

def extract_task_dataset(task_ids):
    result = []
    for index, task_id in enumerate(task_ids):
        # Load the appworld environment for the task
        with AppWorld(
            task_id=task_id,
            experiment_name=experiment_name,
        ) as world:
            # Load the agent with the task to solve
            task_id = f"Task Id: {task_id}"
            instruction = world.task.instruction
            result.append(f"{task_id}\n{instruction}")
    return result


def load_environment() -> AppWorldToolOnlyEnv:
    train_task_ids = load_task_ids("train")
    eval_task_ids = load_task_ids("eval")
    train_dataset = extract_task_dataset(train_task_ids)
    eval_dataset = extract_task_dataset(eval_task_ids)
    for index, task_id in enumerate(train_task_ids):
        # Load the appworld environment for the task
        with AppWorld(
            task_id=task_id,
            experiment_name=experiment_name,
        ) as world:
            # Load the agent with the task to solve
            task_id = f"Task Id: {task_id}"
            instruction = world.task.instruction
            train_dataset.append(f"{task_id}\n{instruction}")
    
    env = AppWorldToolOnlyEnv(dataset=dataset, eval_dataset=eval_dataset)
    return env
