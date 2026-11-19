"""Separate the scientific plan from candidate implementation in the pinned engine."""
import json
from contextvars import ContextVar

from . import llm_backend as lb, roles

PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["plan", "difficulty"],
    "properties": {
        "plan": {"type": "string", "minLength": 1, "maxLength": 6000},
        "difficulty": {"enum": ["simple", "intermediate", "complex"]},
    },
}


def install(bridge, runnable):
    from agents import debug_agent
    from agents.coder import base_coder
    from agents.coder.base_coder import extract_code

    original = base_coder.plan_and_code_query
    debug_depth = ContextVar("delegated_debug_depth", default=0)
    original_debug = debug_agent.run

    def debug_with_depth(agent, parent_node):
        depth = 0
        ancestor = parent_node
        while ancestor is not None and ancestor.stage == "debug":
            depth += 1
            ancestor = ancestor.parent
        token = debug_depth.set(depth)
        try:
            return original_debug(agent, parent_node)
        finally:
            debug_depth.reset(token)

    roles.replace_everywhere(original_debug, debug_with_depth, ("agents", "engine", "utils"))
    debug_agent.run = debug_with_depth

    def split(agent_instance, prompt, retries=3):
        temperature = agent_instance.acfg.code.temp
        if isinstance(prompt, dict):
            source = "\n\n".join(str(prompt.get(key, "")) for key in ("system", "user", "assistant"))
        else:
            source = str(prompt)
        stage = roles.outer_role()
        if stage == "debug":
            from ..executor_catalog import DIFFICULTIES
            plan = {"plan": "Repair the reported failure while preserving the algorithm and evaluator contract.",
                    "difficulty": DIFFICULTIES[min(debug_depth.get(), len(DIFFICULTIES) - 1)]}
        else:
            answer = bridge.catalog_call(bridge.delegation["planner"], "planner",
                {"system": "Plan one ML experiment. Return only the structured plan and classify the "
                           "difficulty of implementing it, independently of scientific difficulty. "
                           "Specify the candidate interface, validation, and changes. Write no code. "
                           "The supplied task may also describe a later coder response format.",
                 "user": source}, PLAN_SCHEMA, temperature, max_tokens=2000)
            plan = json.loads(answer) if isinstance(answer, str) else answer
        failure = ""
        for model in bridge.delegation["implementation"][plan["difficulty"]]:
            try:
                answer = bridge.catalog_call(model, "coder",
                    {"system": "Implement the supplied plan, honoring the task and evaluator contract. "
                               "Return the complete runnable program in one fenced python block.",
                     "user": f"{source}\n\nApproved plan:\n{plan['plan']}\n{failure}"},
                    None, temperature)
            except lb.BackendError as exc:
                if not lb.is_provider_unavailable(exc):
                    raise
                failure = "The previous executor is unavailable. Implement the same plan."
                continue
            code = extract_code(answer)
            if runnable(code):
                return plan["plan"], code
            failure = "The previous response did not contain a syntactically valid complete program."
        raise lb.BackendError(f"implementation exhausted its configured routes: {failure}")

    roles.replace_everywhere(original, split, ("agents", "engine", "utils"))
    base_coder.plan_and_code_query = split
