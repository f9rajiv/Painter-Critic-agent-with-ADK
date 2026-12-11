"""The one model and the one canvas that the Painter and the Critic share."""
from dotenv import dotenv_values
from google.adk.agents.context import Context
from google.adk.models import LlmRequest
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

from canvas import Canvas

settings = dotenv_values(".env")

lehmus_model = LiteLlm(
    model=settings["LEHMUS_MODEL"],
    api_base=settings["LEHMUS_API_BASE"],
    api_key=settings["LEHMUS_API_KEY"],
)

shared_canvas = Canvas()


def attach_canvas_image(callback_context: Context, llm_request: LlmRequest) -> None:
    """Before every model call, add the current canvas, enlarged 3x, as a user message."""
    image_part = types.Part.from_bytes(
        data=shared_canvas.to_png_bytes(scale=3), mime_type="image/png"
    )
    note = types.Part(
        text="Current canvas, shown enlarged 3x. Coordinates are still 0 to 199."
    )
    llm_request.contents.append(types.Content(role="user", parts=[note, image_part]))
    return None
