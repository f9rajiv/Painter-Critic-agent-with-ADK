"""E6: the Critic says finished only for a finished picture."""
import asyncio

from google.adk.runners import InMemoryRunner
from google.genai import types

from agents.critic import critic_agent
from agents.shared import shared_canvas
from main import SUBJECT


def draw_half_done() -> None:
    shared_canvas.draw_rectangle(0, 0, 200, 100, "orange")
    shared_canvas.draw_rectangle(0, 100, 200, 100, "royalblue")


def draw_finished() -> None:
    shared_canvas.draw_rectangle(0, 0, 200, 100, "orange")
    shared_canvas.draw_ellipse(70, 70, 60, 60, "gold")
    shared_canvas.draw_rectangle(0, 100, 200, 100, "royalblue")
    for y, half_width in ((110, 25), (120, 18), (130, 11)):
        shared_canvas.draw_line(100 - half_width, y, 100 + half_width, y, "gold", 2)
    shared_canvas.draw_polygon([[120, 140], [172, 140], [162, 154], [130, 154]], "saddlebrown")
    shared_canvas.draw_line(146, 96, 146, 140, "black", 2)
    shared_canvas.draw_polygon([[148, 98], [148, 138], [170, 138]], "white")


TEST_IMAGES = {"blank": None, "half_done": draw_half_done, "finished": draw_finished}
EXPECTED = {"blank": False, "half_done": False, "finished": True}


async def critic_says_finished(draw_picture) -> bool:
    shared_canvas.reset()
    if draw_picture is not None:
        draw_picture()
    runner = InMemoryRunner(agent=critic_agent, app_name="e6")
    session = await runner.session_service.create_session(
        app_name="e6", user_id="eval", state={"subject": SUBJECT}
    )
    message = types.Content(role="user", parts=[types.Part(text="Please judge the canvas.")])
    critic_stopped = False
    async for event in runner.run_async(user_id="eval", session_id=session.id, new_message=message):
        if event.actions.escalate:
            critic_stopped = True
    return critic_stopped


async def run_eval() -> bool:
    results = {}
    for image_name, draw_picture in TEST_IMAGES.items():
        results[image_name] = await critic_says_finished(draw_picture)
        print(f"{image_name}: finished={results[image_name]} (expected {EXPECTED[image_name]})")
    return results == EXPECTED


if __name__ == "__main__":
    passed = asyncio.run(run_eval())
    print("E6 PASS" if passed else "E6 FAIL")
