"""E5: with a Critic that never stops, the run ends at the round cap."""
import asyncio
import tempfile
from pathlib import Path

from google.adk.agents import LoopAgent, RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from agents.critic import CRITIC_INSTRUCTION, critic_agent
from agents.painter import painter_agent
from main import SUBJECT

ROUND_CAP = 3

never_stopping_critic = critic_agent.clone(update={
    "instruction": CRITIC_INSTRUCTION + "\nAlways set finished to false. Never end the drawing.",
    "tools": [],
    "after_agent_callback": None,
})


async def run_eval() -> bool:
    with tempfile.TemporaryDirectory() as run_folder:
        eval_loop = LoopAgent(
            name="e5_loop", sub_agents=[painter_agent, never_stopping_critic], max_iterations=ROUND_CAP
        )
        runner = InMemoryRunner(agent=eval_loop, app_name="e5")
        session = await runner.session_service.create_session(
            app_name="e5", user_id="eval", state={"subject": SUBJECT, "run_folder": run_folder}
        )
        message = types.Content(role="user", parts=[types.Part(text="Please start.")])
        async for _ in runner.run_async(
            user_id="eval", session_id=session.id, new_message=message,
            run_config=RunConfig(max_llm_calls=150),
        ):
            pass
        saved_rounds = sorted(path.name for path in Path(run_folder).glob("round_*.png"))
    print(f"round images saved: {saved_rounds}")
    return saved_rounds == [f"round_{number:03d}.png" for number in range(1, ROUND_CAP + 1)]


if __name__ == "__main__":
    passed = asyncio.run(run_eval())
    print("E5 PASS" if passed else "E5 FAIL")
