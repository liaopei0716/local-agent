from __future__ import annotations

import re

from app.models import IncomingMessage, StepType, TaskPlan, TaskStep


class MessageRouter:
    """
    Basic intent parser:
    - /tool <name> <json_args>
    - /calc <expression>
    - otherwise fallback to llm + summary
    """

    TOOL_PATTERN = re.compile(r"^/tool\s+([a-zA-Z0-9._-]+)\s*(.*)$")
    CALC_PATTERN = re.compile(r"^/calc\s+(.+)$")
    MEM_SET_PATTERN = re.compile(r"^/mem-set\s+([^\s]+)\s+(.+)$")
    MEM_GET_PATTERN = re.compile(r"^/mem-get\s+([^\s]+)$")

    def build_plan(self, message: IncomingMessage) -> TaskPlan:
        text = message.content.strip()

        tool_match = self.TOOL_PATTERN.match(text)
        if tool_match:
            name, args_blob = tool_match.groups()
            args = {}
            if args_blob:
                args = {"raw": args_blob}
            return TaskPlan(
                steps=[
                    TaskStep(
                        step_type=StepType.tool,
                        instruction=f"Execute {name}",
                        tool_name=name,
                        tool_args=args,
                    ),
                    TaskStep(step_type=StepType.summary, instruction="Summarize tool output"),
                ]
            )

        calc_match = self.CALC_PATTERN.match(text)
        if calc_match:
            expr = calc_match.group(1).strip()
            return TaskPlan(
                steps=[
                    TaskStep(
                        step_type=StepType.tool,
                        instruction=f"Calculate expression: {expr}",
                        tool_name="calculator.eval",
                        tool_args={"expression": expr},
                    ),
                    TaskStep(step_type=StepType.summary, instruction="Summarize calculation result"),
                ]
            )

        mem_set = self.MEM_SET_PATTERN.match(text)
        if mem_set:
            key, value = mem_set.groups()
            return TaskPlan(
                steps=[
                    TaskStep(
                        step_type=StepType.tool,
                        instruction=f"Set memory key {key}",
                        tool_name="memory.kv",
                        tool_args={"action": "set", "key": key, "value": value},
                    ),
                    TaskStep(step_type=StepType.summary, instruction="Summarize memory write result"),
                ]
            )

        mem_get = self.MEM_GET_PATTERN.match(text)
        if mem_get:
            key = mem_get.group(1)
            return TaskPlan(
                steps=[
                    TaskStep(
                        step_type=StepType.tool,
                        instruction=f"Get memory key {key}",
                        tool_name="memory.kv",
                        tool_args={"action": "get", "key": key},
                    ),
                    TaskStep(step_type=StepType.summary, instruction="Summarize memory read result"),
                ]
            )

        return TaskPlan(
            steps=[
                TaskStep(step_type=StepType.llm, instruction=text),
                TaskStep(step_type=StepType.summary, instruction="Summarize LLM output"),
            ]
        )
