from pathlib import Path

import json
import anthropic
from dotenv import load_dotenv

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
}]

def read_file(path: str) -> str:
    target = Path(path)
    if target.is_dir():
        return "\n".join(path_of_item.name for path_of_item in target.iterdir())
    
    return target.read_text()

def run_tool(name: str, arguments: dict) -> str:
    if name == "read_file":
        return read_file(arguments["path"])
    raise ValueError(f"Unknown tool: {name}")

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
        print("\nresponse.content:")
        for block in response.content:
            print(block.model_dump_json(indent=2))
            if block.type == "text":
                print(f"[assistant] {block.text}")
            elif block.type == "tool_use":
                print(f"[tool call] {block.name}({block.input})")
                result = run_tool(block.name, block.input)
                print(f"[tool result] {result[:200]}{'...' if len(result) > 200 else ''}")
                tool_result = {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                }
                tool_results.append(tool_result)

        print("\nresponse.stop_reason:")
        print(response.stop_reason)
        if response.stop_reason == "end_turn":
            return next((block.text for block in response.content if block.type == "text"), "")
        if not tool_results:
            raise RuntimeError(f"Model stopped without tool calls: {response.stop_reason}")

        tool_results_message = {"role": "user", "content": tool_results}
        messages.append(tool_results_message)
        print("\nmessages:")
        print(json.dumps(messages, indent=2, default=lambda obj: obj.model_dump()))

    raise RuntimeError(f"Agent did not terminate within {max_turns} turns")

# agent("What does the project in sample_project do? First get a directory listing, then read and summarise one file at a time before moving onto the next one.")
agent("What functions does sample_project/utils.py define?")