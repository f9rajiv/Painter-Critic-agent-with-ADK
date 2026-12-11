"""Painter and Critic: checks the user's request, then runs the drawing rounds with ADK's LoopAgent."""
import argparse
import asyncio
import re
import shutil
from datetime import datetime
from pathlib import Path

from google.adk.agents import LoopAgent, RunConfig, SequentialAgent
from google.adk.plugins import DebugLoggingPlugin
from google.adk.runners import InMemoryRunner
from google.genai import types

from agents.critic import critic_agent
from agents.painter import painter_agent
from agents.request_checker import request_checker_agent, start_drawing_if_drawable

SUBJECT = "a sunset over the sea with a sailboat"
MAX_ROUNDS = 30
MAX_MODEL_CALLS = 500  # ADK's own default (run_config.py), set here so the bound is visible
APP_NAME = "painter_critic"
USER_ID = "student"


def folder_name_part(subject: str) -> str:
    """Turn a subject into a short, safe piece of a folder name, such as a-man-skiing."""
    words = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")
    return words[:50].rstrip("-") or "untitled"


async def main(request: str, max_rounds: int) -> None:
    run_folder = Path("runs") / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_folder.mkdir(parents=True)

    painting_loop = LoopAgent(
        name="painting_loop",
        sub_agents=[painter_agent, critic_agent],
        max_iterations=max_rounds,
        before_agent_callback=start_drawing_if_drawable,
    )
    drawing_request = SequentialAgent(
        name="drawing_request",
        sub_agents=[request_checker_agent, painting_loop],
    )
    conversation_log = DebugLoggingPlugin(output_path=str(run_folder / "conversation_log.yaml"))
    runner = InMemoryRunner(agent=drawing_request, app_name=APP_NAME, plugins=[conversation_log])
    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        state={"run_folder": str(run_folder)},
    )
    user_message = types.Content(role="user", parts=[types.Part(text=request)])

    critic_stopped = False
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=user_message,
        run_config=RunConfig(max_llm_calls=MAX_MODEL_CALLS),
    ):
        for call in event.get_function_calls():
            print(f"[{event.author}] {call.name}")
        if event.actions.escalate:
            critic_stopped = True
        if event.is_final_response() and event.content and event.content.parts and event.content.parts[0].text:
            print(f"[{event.author}] {event.content.parts[0].text}")

    finished_session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    subject = finished_session.state.get("subject")
    name_part = folder_name_part(subject) if subject else "refused"
    run_folder = run_folder.rename(run_folder.with_name(f"{run_folder.name}_{name_part}"))
    rounds_done = finished_session.state.get("round_number", 0)
    if rounds_done == 0:
        print(f"No drawing was made. Log: {run_folder / 'conversation_log.yaml'}")
        return
    shutil.copyfile(run_folder / f"round_{rounds_done:03d}.png", run_folder / "final.png")
    reason = "the Critic stopped it" if critic_stopped else f"it reached the {max_rounds}-round cap"
    print(f"Finished after {rounds_done} rounds because {reason}. Final image: {run_folder / 'final.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Painter and Critic drawing rounds.")
    parser.add_argument("request", nargs="?", default=SUBJECT, help="what to draw, in your own words")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS, help="maximum rounds, at most 30")
    arguments = parser.parse_args()
    asyncio.run(main(arguments.request.strip() or SUBJECT, min(arguments.rounds, MAX_ROUNDS)))
