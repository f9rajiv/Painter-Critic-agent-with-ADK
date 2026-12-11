"""The Painter: draws the subject on the shared canvas with six shape tools."""
import hashlib
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context

from agents.shared import attach_canvas_image, lehmus_model, shared_canvas

PAINTER_INSTRUCTION = """You are the Painter. You draw {subject} on a canvas.

The canvas is 200 x 200 pixels. Every coordinate you give a tool must be from 0 to 199.
(0, 0) is the top-left corner. x grows to the right and y grows downwards.
The image you are shown is enlarged 3x so you can see detail, but you still draw in 200 x 200.

How to work:
- Look at the current canvas first. Keep what is already there and build on it.
- Draw back to front: background first, then large shapes, then small details.
- When one shape is partly hidden behind another, draw the hidden shape first
  and the shape in front of it afterwards, so the front shape covers it.
- When you repaint a background area, redraw everything that was in front of it
  afterwards, in the same back-to-front order.
- Never repaint the whole canvas or a large background area. Repaint only the area you are fixing.
- Make every change with the drawing tools. There is no other way to draw.
- When you have finished this turn, reply with one short sentence saying what you drew.

Steps the Critic asked for in earlier rounds (empty at first):
{build_log?}
The results of these steps should still be on the canvas. If one is missing, restore it.

Feedback from the Critic on the last round (empty in the first round):
{critic_feedback?}

If there is feedback:
- Keep everything listed under what_works exactly as it is. Do not redraw it.
- Fix only the items in what_to_change, starting with next_step.
- To fix a shape in the wrong place, prefer painting over it with the colour that belongs there.
- erase_area paints the area WHITE. If you use it, in the same turn:
  1. repaint the whole erased area with the background colour around it,
  2. then redraw the shapes that belong there.
- Before you finish your turn, look at the image. No white patches may remain unless they are meant to be white.
"""


def save_round_image(callback_context: Context) -> None:
    """After each Painter turn, save the canvas as round_001.png, round_002.png, ..."""
    round_number = callback_context.state.get("round_number", 0) + 1
    callback_context.state["round_number"] = round_number
    run_folder = Path(callback_context.state["run_folder"])
    shared_canvas.save_png(str(run_folder / f"round_{round_number:03d}.png"))
    return None


STALL_NOTE = (
    "The canvas did not change at all during the Painter's last turn, so your last next_step "
    "is already done or cannot be seen. Do not ask for it again. Choose a different change, "
    "or set finished to true if nothing else is wrong."
)


def check_for_stall(callback_context: Context) -> None:
    """After each Painter turn, tell the Critic when the canvas did not change at all."""
    canvas_fingerprint = hashlib.sha256(shared_canvas.image.tobytes()).hexdigest()
    unchanged = canvas_fingerprint == callback_context.state.get("canvas_fingerprint")
    callback_context.state["canvas_fingerprint"] = canvas_fingerprint
    callback_context.state["stall_note"] = STALL_NOTE if unchanged else ""
    return None


painter_agent = LlmAgent(
    name="painter",
    model=lehmus_model,
    description="Draws the subject on the shared 200x200 canvas using shape tools.",
    instruction=PAINTER_INSTRUCTION,
    tools=[
        shared_canvas.draw_rectangle,
        shared_canvas.draw_ellipse,
        shared_canvas.draw_line,
        shared_canvas.draw_polygon,
        shared_canvas.draw_arc,
        shared_canvas.erase_area,
    ],
    include_contents="none",
    before_model_callback=attach_canvas_image,
    after_agent_callback=[save_round_image, check_for_stall],
)
