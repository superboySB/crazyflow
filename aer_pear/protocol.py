"""The one-token command grammar and PEAR conversation shared by policy and simulator."""

from __future__ import annotations

import json

from pear.agent_loop.protocol import JsonBlockProtocol

SCHEMA = {"flight": ("move",)}
PREFIX = '```json\n{"flight":{"move":'
SUFFIX = "}}\n```"
FACTS = """Navigate a small drone indoors at fixed height. The front camera is 35 cm above the floor.
Find the object named in the task. Left and right refer to the initial view. Get close, avoiding furniture.
Use one motion per turn. You will get a fresh image after moving. Maximum 10 turns.
flight.move codes:
0 STOP once within 1.25 m of the target. You must STOP to succeed.
1 turn left 60°, 2 left 36°, 3 left 18°, 4 straight, 5 right 18°, 6 right 36°, 7 right 60°.
Each of 1 to 7 then advances up to 105 cm in the new direction, braking at obstacles.
8 rotate left 60° in place. 9 rotate right 60° in place.
The state shows the previous move, clearances in cm (400 means open), and motion actually achieved.
If blocked short of the target, go around. Re-check the target after turning."""
REMINDER = "Choose the next flight.move digit. Return a single fenced json action block."


def action(code: int) -> dict:
    if type(code) is not int or not 0 <= code <= 9:
        raise ValueError("Expected a single motion digit")
    return {"flight": {"move": code}}


def parse(text: str) -> int:
    matches = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(text.split("</think>")[-1])
    if not matches:
        raise ValueError("Missing PEAR action")
    obj = json.loads(matches[-1])
    JsonBlockProtocol.check_action(obj, SCHEMA)
    code = obj["flight"]["move"]
    action(code)
    return code


def system(instruction: str) -> str:
    return JsonBlockProtocol.system_prompt(
        "{environment}## TASK\n\n{instruction}", FACTS, instruction
    )
