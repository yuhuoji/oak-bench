"""Compatibility shim: adapts cuga v0.2.6 CugaAgent to the v0.2.9+ SDK interface.

oak-bench expects:
  - CugaAgent(tool_provider=..., callbacks=..., special_instructions=...)
  - agent.invoke([HumanMessage(...)], thread_id=..., user_context=..., track_tool_calls=...)
    -> InvokeResult(answer=..., tool_calls=...)
  - agent.policies.list() / agent.policies.delete(id)
  - agent._auto_load_policies = False

cuga v0.2.6 provides:
  - CugaAgent(tool_provider=..., model_settings=..., langfuse_handler=..., instructions=...)
  - agent.execute(task_str, thread_id=...) -> Tuple[str, Dict, List, List]
  - No policies attribute
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
from loguru import logger
from pydantic import BaseModel, Field


def _load_mcp_prompt_template():
    from langchain_core.prompts import PromptTemplate
    import cuga.backend.cuga_graph.nodes.cuga_lite as _lite_pkg

    prompts_dir = Path(_lite_pkg.__file__).parent / "prompts" / "mcp_prompt.jinja2"
    return PromptTemplate.from_file(str(prompts_dir), template_format="jinja2", encoding="utf-8")


def _make_minimal_state():
    """Build a lightweight stand-in for AgentState.

    cuga v0.2.6 eval_with_tools_async accesses state.variables_manager after
    code execution to store newly-created variables. The full AgentState has
    many required Pydantic fields (input, url, …) that are irrelevant here.
    We provide only the variables_manager property backed by a plain
    VariablesManager so the sandbox path doesn't crash.
    """
    from cuga.backend.cuga_graph.state.agent_state import VariablesManager

    class _MinimalState:
        def __init__(self):
            self._vm = VariablesManager()

        @property
        def variables_manager(self):
            return self._vm

    return _MinimalState()


class InvokeResult(BaseModel):
    answer: str = Field(default="")
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    thread_id: str = Field(default="")
    error: Optional[str] = Field(default=None)

    def __str__(self) -> str:
        return self.answer


class _NullPolicies:
    """Stub for agent.policies — cuga v0.2.6 has no policy system."""

    async def list(self) -> List[Dict]:
        return []

    async def delete(self, policy_id: str) -> None:
        pass


class CugaAgentCompat:
    """Wraps cuga v0.2.6 CugaAgent to expose the v0.2.9+ SDK invoke() interface."""

    def __init__(
        self,
        tool_provider=None,
        callbacks: Optional[List[Any]] = None,
        special_instructions: Optional[str] = None,
        **kwargs,
    ):
        from cuga.backend.cuga_graph.nodes.cuga_lite.cuga_agent_base import CugaAgent as _BaseAgent

        init_kwargs: Dict[str, Any] = {}
        if tool_provider is not None:
            init_kwargs["tool_provider"] = tool_provider
        if special_instructions is not None:
            init_kwargs["instructions"] = special_instructions

        init_kwargs["prompt_template"] = _load_mcp_prompt_template()

        self._agent = _BaseAgent(**init_kwargs)
        self._callbacks = callbacks or []
        self._auto_load_policies = False
        self.policies = _NullPolicies()

    async def initialize(self):
        await self._agent.initialize()

    async def invoke(
        self,
        messages: List[Any],
        thread_id: Optional[str] = None,
        user_context: Optional[str] = None,
        track_tool_calls: bool = True,
        **kwargs,
    ) -> InvokeResult:
        task_text = ""
        for msg in messages:
            content = getattr(msg, "content", str(msg))
            if content:
                task_text = content
                break

        if user_context:
            task_text = f"{user_context}\n\n{task_text}"

        if not self._agent.initialized:
            await self._agent.initialize()

        try:
            state = _make_minimal_state()
            answer, metrics, state_messages, chat_messages = await self._agent.execute(
                task=task_text,
                thread_id=thread_id,
                state=state,
            )
        except Exception as e:
            logger.error(f"CugaAgent.execute() failed: {e}")
            return InvokeResult(answer="", error=str(e))

        tool_calls = []
        if track_tool_calls:
            try:
                from cuga.backend.activity_tracker.tracker import ActivityTracker
                import json as _json

                _tracker = ActivityTracker()
                for step in _tracker.steps:
                    if step.name and "api_call" in step.name:
                        try:
                            call_data = _json.loads(step.data) if step.data else {}
                            tool_calls.append(
                                {
                                    "name": call_data.get("function_name", ""),
                                    "args": call_data.get("args", {}),
                                }
                            )
                        except (ValueError, TypeError):
                            continue
            except Exception as e:
                logger.warning(f"Failed to extract tool calls from tracker: {e}")

        return InvokeResult(
            answer=answer or "",
            tool_calls=tool_calls,
            thread_id=thread_id or "",
        )

    @property
    def initialized(self) -> bool:
        return getattr(self._agent, "initialized", False)
