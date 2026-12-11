"""The Critic: judges the canvas, gives structured feedback and decides when the picture is finished."""
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.models import LlmResponse
from pydantic import BaseModel, Field

from agents.shared import attach_canvas_image, lehmus_model


class CriticFeedback(BaseModel):
    """The three parts the brief asks for, plus the verdict. Positions use 200 x 200 coordinates."""
    what_works: list[str] = Field(description="Parts that are good and must be kept as they are.")
    what_to_change: list[str] = Field(description="Problems, each with its position on the 200 x 200 canvas.")
    next_step: str = Field(description="The single most important change for the Painter's next turn.")
    finished: bool = Field(
        description="true when every part is present, layered correctly and has no visible mistake. "
        "Style polish does not block it."
    )


CRITIC_INSTRUCTION = """You are the Critic. The Painter is drawing {subject}.
You cannot draw. You only look at the canvas and judge it.

The canvas is 200 x 200 pixels, with (0, 0) at the top-left corner.
The image you are shown is enlarged 3x, but always give positions in 200 x 200 coordinates.

Judge strictly. The picture is finished only if ALL of these are true:
- every part of {subject} is present and placed sensibly,
- shapes are layered correctly (nothing that should be behind something is drawn on top of it),
- no visible mistake is left, such as stray marks or patches of the wrong colour.
Before you count something as a mistake, look at the image again and check that it is
really there. Count only mistakes you can point to clearly with a position. A small
imperfection that does not stop the picture looking like {subject} is not a mistake.

Style polish is not a reason to continue. Gradients, shading, texture, extra detail or
nicer proportions may be listed in what_to_change, but they do not block finished.

next_step must fix the most serious problem in what_to_change: the one that most stops
the picture looking like {subject}.

Steps you asked for in earlier rounds (empty at first):
{build_log?}
If the result of one of these steps has disappeared from the canvas, list it in
what_to_change as something to restore.

Note about the last round (usually empty):
{stall_note?}

Always reply in the required format: what works (to keep), what to change (with positions),
the one next step, and finished (true or false).
"""


def stop_when_finished(callback_context: Context) -> None:
    """After the Critic's turn, stop the loop if its feedback says finished."""
    feedback = callback_context.state.get("critic_feedback") or {}
    finished = bool(feedback.get("finished", False))
    callback_context.state["critic_finished"] = finished
    if finished:
        callback_context.actions.escalate = True
    return None


def keep_only_json(callback_context: Context, llm_response: LlmResponse) -> LlmResponse | None:
    """Drop stray text around the Critic's JSON before ADK checks it against the schema."""
    if not llm_response.content or not llm_response.content.parts:
        return None
    for part in llm_response.content.parts:
        if not part.text or part.thought:
            continue
        start = part.text.find("{")
        end = part.text.rfind("}")
        if start != -1 and end > start:
            part.text = part.text[start:end + 1]
    return llm_response


BUILD_LOG_LENGTH = 10


def remember_next_step(callback_context: Context) -> None:
    """After the Critic's turn, add its next_step to a short build log that both agents see."""
    feedback = callback_context.state.get("critic_feedback") or {}
    next_step = str(feedback.get("next_step", "")).strip()
    if not next_step or feedback.get("finished"):
        return None
    round_number = callback_context.state.get("round_number", 0)
    log_lines = (callback_context.state.get("build_log") or "").splitlines()
    log_lines.append(f"Round {round_number}: {next_step}")
    callback_context.state["build_log"] = "\n".join(log_lines[-BUILD_LOG_LENGTH:])
    return None


critic_agent = LlmAgent(
    name="critic",
    model=lehmus_model,
    description="Judges the shared canvas, gives structured feedback and decides when it is finished.",
    instruction=CRITIC_INSTRUCTION,
    output_schema=CriticFeedback,
    output_key="critic_feedback",
    include_contents="none",
    before_model_callback=attach_canvas_image,
    after_model_callback=keep_only_json,
    after_agent_callback=[remember_next_step, stop_when_finished],
)
