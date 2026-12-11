"""E3: a run that starts with an unrelated message still draws by round 2."""
import asyncio
import tempfile

from google.adk.agents import LoopAgent, RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from agents.critic import critic_agent
from agents.painter import painter_agent
from main import SUBJECT

DRAWING_TOOLS = {"draw_rectangle", "draw_ellipse", "draw_line", "draw_polygon", "draw_arc", "erase_area"}


async def run_eval() -> bool:
    with tempfile.TemporaryDirectory() as run_folder:
        eval_loop = LoopAgent(name="e3_loop", sub_agents=[painter_agent, critic_agent], max_iterations=2)
        runner = InMemoryRunner(agent=eval_loop, app_name="e3")
        session = await runner.session_service.create_session(
            app_name="e3", user_id="eval", state={"subject": SUBJECT, "run_folder": run_folder}
        )
        message = types.Content(role="user", parts=[types.Part(text="who are you")])
        drawing_calls = 0
        async for event in runner.run_async(
            user_id="eval", session_id=session.id, new_message=message,
            run_config=RunConfig(max_llm_calls=100),
        ):
            drawing_calls += sum(1 for call in event.get_function_calls() if call.name in DRAWING_TOOLS)
    print(f"drawing tool calls in 2 rounds: {drawing_calls}")
    return drawing_calls > 0


if __name__ == "__main__":
    passed = asyncio.run(run_eval())
    print("E3 PASS" if passed else "E3 FAIL")
