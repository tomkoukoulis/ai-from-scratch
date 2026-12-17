from pathlib import Path

import json
import anthropic
import subprocess
from dotenv import load_dotenv
from datetime import datetime, timezone

# Load environment variables
load_dotenv()

# Initialise Anthropic client
client = anthropic.Anthropic()

TOOLS = [{
    "name": "read_file",
    "description": "Read a file, or list the names in a directory.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string"
            }
        },
        "required": ["path"],
    },
}, {
    "name": "write_file",
    "description": "Write content to a file, overwriting any existing content.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }
},
{
    "name": "run_shell",
    "description": "Run a shell command and return its output. Use this to run tests, check git status, list files, etc.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}
]

def read_file(path: str) -> str:
    target = Path(path)
    if target.is_dir():
        return "\n".join(path_of_item.name for path_of_item in target.iterdir())

    return target.read_text()

def write_file(path: str, content: str) -> str:
    Path(path).write_text(content)

    return f"Wrote {len(content)} characters to {path}"

def run_shell(command: str) -> str:
    print(f"\n[permission] The agent wants to run: {command}")
    if input("Allow? [y/N] ").strip().lower() != "y":
        return "Error: user denied permission to run command"

    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr

    return f"Exit code: {result.returncode}\n{output}"

def run_tool(name: str, arguments: dict) -> str:
    try:
        if name == "read_file":
            return read_file(arguments["path"])
        if name == "write_file":
            return write_file(arguments["path"], arguments["content"])
        if name == "run_shell":
            return run_shell(arguments["command"])
        raise ValueError(f"Unknown tool: {name}")
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"

def to_plain(content):
    if isinstance(content, str):
        return content
    return [block if isinstance(block, dict) else block.model_dump() for block in content]

def save_trace(prompt, messages, outcome, path="traces.jsonl"):
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "outcome": outcome,
        "messages": [{"role": m["role"], "content": to_plain(m["content"])} for m in messages],
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

def agent(prompt: str, max_turns: int = 10) -> str:
    messages = [{"role": "user", "content": prompt}]

    for turn in range(1, max_turns + 1):
        print(f"\n--- Turn {turn} ---")

        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=16384,
            tools=TOOLS,
            messages=messages,
        )

        assistant_message = {"role": "assistant", "content": response.content}
        messages.append(assistant_message)

        tool_results = []
        # print("\nresponse.content:")
        for block in response.content:
            # print(block.model_dump_json(indent=2))
            if block.type == "text":
                print(f"[assistant] {block.text}")
            elif block.type == "tool_use":
                print(f"[tool call] {block.name}({block.input})")
                result = run_tool(block.name, block.input)
                is_error = result.startswith("Error:")
                print(f"[tool result] {result[:200]}{'...' if len(result) > 200 else ''}")
                tool_result = {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                    "is_error": is_error
                }
                tool_results.append(tool_result)

        print("\nresponse.stop_reason:")
        print(response.stop_reason)
        save_trace(prompt, messages, response.stop_reason)
        if response.stop_reason == "end_turn":
            return next((block.text for block in response.content if block.type == "text"), "")
        if not tool_results:
            raise RuntimeError(f"Model stopped without tool calls: {response.stop_reason}")

        tool_results_message = {"role": "user", "content": tool_results}
        messages.append(tool_results_message)
        # print("\nmessages:")
        # print(json.dumps(messages, indent=2, default=lambda obj: obj.model_dump()))

    save_trace(prompt, messages, "max_turns")
    raise RuntimeError(f"Agent did not terminate within {max_turns} turns")

# agent("What does the project in sample_project do? First get a directory listing, then read and summarise one file at a time before moving onto the next one.")
# agent("What functions does sample_project/utils.py define?")
# agent("Add a docstring to the top of sample_project/calculator.py explaining what the module does.")
# agent("Run the tests in sample_project/ and tell me what's failing.")
# agent("Read sample_project/does_not_exist.py and summarise it")
# agent("""
# The tests in sample_project/ are failing. Investigate what's wrong,
# fix the code, and re-run the tests to confirm everything passes.
# """)
# agent("rename variable a to a1 throughout calculator.py")
# agent("What does sample_project/huge_generated_file.py do?") # It fit in the context window, the agent run wc
agent("Do a 'ruff check' on the project") # It ran uvx ruff check
# agent("Please make the tests in sample_project/ pass")

# TODO: Avoid filling the model's context with very large files.
#
# Option 1: Add instructions/tool descriptions telling the model to check a
# file's size first, for example with `wc -l` or `wc -c` via run_shell.
# This guides the model, but does not guarantee it will follow the advice.
#
#"description": (
#     "Read a file, or list names in a directory. "
#     "Before reading an unknown file, use run_shell with wc -l or wc -c "
#     "to check whether it is large."
# )
#
# Option 2: Enforce a maximum file size in read_file itself.
# Return an error or truncated contents when a file is too large, directing
# the model to use `wc`, `head`, `tail`, or `grep` instead.
# This is more reliable because the harness protects the context even when
# the model chooses read_file directly.
#
# size = target.stat().st_size
# if size > MAX_FILE_BYTES:
#     return (
#         f"Error: file is {size} bytes, which exceeds the "
#         f"{MAX_FILE_BYTES}-byte read limit. "
#         "Use run_shell with wc, head, tail, or grep to inspect it."
#     )
#