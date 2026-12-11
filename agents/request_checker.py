"""The request checker: decides whether the user's request can be drawn and turns it into a subject."""
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.genai import types
from pydantic import BaseModel, Field

from agents.shared import lehmus_model


class RequestCheck(BaseModel):
    """The checker's verdict on the user's request."""
    drawable: bool = Field(description="true if the request describes something that can be drawn as a picture.")
    subject: str = Field(description="The request rewritten as a short, clear subject to draw. Empty if not drawable.")
    reason: str = Field(description="One sentence explaining the verdict.")


REQUEST_CHECKER_INSTRUCTION = """You check drawing requests before any drawing starts.
The drawing is made with simple shapes (rectangles, ellipses, lines, polygons, arcs)
on a 200 x 200 canvas.

Read the user's message.
- If it describes something that can be drawn as a picture, set drawable to true and
  write it as a short, clear subject, for example "draw me a cat pls" becomes "a cat".
- If it is a question, a greeting, an abstract idea with no visible form, or anything
  else that cannot be drawn as a picture, set drawable to false and leave subject empty.
Always explain your verdict in one sentence in reason.
"""


def start_drawing_if_drawable(callback_context: Context) -> types.Content | None:
    """Before the painting loop: pass the subject on, or skip the loop with the reason."""
    check = callback_context.state.get("request_check") or {}
    if check.get("drawable") and check.get("subject", "").strip():
        callback_context.state["subject"] = check["subject"].strip()
        return None
    reason = check.get("reason", "The request could not be checked.")
    return types.Content(role="model", parts=[types.Part(text=f"I cannot draw this request. {reason}")])


request_checker_agent = LlmAgent(
    name="request_checker",
    model=lehmus_model,
    description="Checks whether the user's request can be drawn and turns it into a clear subject.",
    instruction=REQUEST_CHECKER_INSTRUCTION,
    output_schema=RequestCheck,
    output_key="request_check",
)
