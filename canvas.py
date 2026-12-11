"""The 200x200 canvas and its drawing tools. This file never imports ADK."""
import io

from PIL import Image, ImageColor, ImageDraw

CANVAS_SIZE = 200
COORDINATE_MIN = -200
COORDINATE_MAX = 400


class Canvas:
    """A 200x200 picture that the Painter draws on and both agents look at."""

    def __init__(self, background: str = "white"):
        self.background_colour = background
        self.image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), background)
        self.drawing = ImageDraw.Draw(self.image)

    def reset(self, background: str = "white") -> None:
        """Wipe the canvas back to blank, keeping this same object."""
        self.background_colour = background
        self.image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), background)
        self.drawing = ImageDraw.Draw(self.image)

    def to_png_bytes(self, scale: int = 1) -> bytes:
        """Return the current picture as PNG bytes. scale=3 makes a 600x600 copy
        with each pixel turned into a 3x3 block, for the agents to see."""
        image_to_send = self.image
        if scale > 1:
            enlarged_size = (CANVAS_SIZE * scale, CANVAS_SIZE * scale)
            image_to_send = self.image.resize(enlarged_size, Image.Resampling.NEAREST)
        buffer = io.BytesIO()
        image_to_send.save(buffer, format="PNG")
        return buffer.getvalue()

    def save_png(self, file_path: str) -> None:
        """Save the current picture to a PNG file, such as round_001.png."""
        self.image.save(file_path, format="PNG")

    def _check_arguments(self, points: list[tuple[int, int]], colour: str) -> str | None:
        """Return an error message if these arguments cannot be drawn, else None."""
        try:
            ImageColor.getrgb(colour)
        except ValueError:
            return f"Unknown colour '{colour}'. Use a name like 'red' or a hex code like '#ff0000'."
        for x, y in points:
            if not (COORDINATE_MIN <= x <= COORDINATE_MAX and COORDINATE_MIN <= y <= COORDINATE_MAX):
                return f"Point ({x}, {y}) is too far out. Use {COORDINATE_MIN} to {COORDINATE_MAX}; the canvas is 0 to 199."
        x_values = [x for x, _ in points]
        y_values = [y for _, y in points]
        if max(x_values) < 0 or min(x_values) >= CANVAS_SIZE or max(y_values) < 0 or min(y_values) >= CANVAS_SIZE:
            return "The shape is entirely outside the canvas (0 to 199). Nothing was drawn."
        return None

    def _check_box(self, x, y, width, height, colours, line_width=1):
        """Check a box-shaped tool's arguments. Return (corners, None) or (None, message)."""
        if width < 1 or height < 1 or line_width < 1:
            return None, "width, height and line widths must be at least 1. Nothing was drawn."
        corners = [(x, y), (x + width - 1, y + height - 1)]
        for colour in colours:
            if colour is not None:
                problem = self._check_arguments(corners, colour)
                if problem is not None:
                    return None, problem
        return corners, None

    def draw_rectangle(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        fill_colour: str,
        outline_colour: str | None = None,
        outline_width: int = 1,
    ) -> dict:
        """Draw a filled rectangle. (0, 0) is the top-left corner of the canvas.

        Args:
            x: Left edge in pixels, counted from the left of the canvas.
            y: Top edge in pixels, counted from the top of the canvas.
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
            fill_colour: A colour name like 'skyblue' or a hex code like '#87ceeb'.
            outline_colour: Optional border colour. Leave it out for no border.
            outline_width: Border thickness in pixels, used only with outline_colour.
        """
        corners, problem = self._check_box(x, y, width, height, [fill_colour, outline_colour], outline_width)
        if problem is not None:
            return {"status": "error", "message": problem}
        self.drawing.rectangle(corners, fill=fill_colour, outline=outline_colour, width=outline_width)
        return {"status": "drawn", "message": f"Rectangle at ({x}, {y}), {width}x{height}, {fill_colour}."}

    def draw_ellipse(self, x: int, y: int, width: int, height: int, fill_colour: str,
                     outline_colour: str | None = None, outline_width: int = 1) -> dict:
        """Draw a filled ellipse (or circle) inside a box. (0, 0) is the top-left corner.

        Args:
            x: Left edge of the box around the ellipse, in pixels.
            y: Top edge of the box around the ellipse, in pixels.
            width: Box width in pixels. Equal width and height make a circle.
            height: Box height in pixels.
            fill_colour: A colour name like 'yellow' or a hex code like '#ffd700'.
            outline_colour: Optional border colour. Leave it out for no border.
            outline_width: Border thickness in pixels, used only with outline_colour.
        """
        corners, problem = self._check_box(x, y, width, height, [fill_colour, outline_colour], outline_width)
        if problem is not None:
            return {"status": "error", "message": problem}
        self.drawing.ellipse(corners, fill=fill_colour, outline=outline_colour, width=outline_width)
        return {"status": "drawn", "message": f"Ellipse in box ({x}, {y}), {width}x{height}, {fill_colour}."}

    def draw_line(self, x1: int, y1: int, x2: int, y2: int, colour: str, line_width: int = 2) -> dict:
        """Draw a straight line from (x1, y1) to (x2, y2). (0, 0) is the top-left corner.

        Args:
            x1: Start point, pixels from the left.
            y1: Start point, pixels from the top.
            x2: End point, pixels from the left.
            y2: End point, pixels from the top.
            colour: A colour name like 'black' or a hex code like '#000000'.
            line_width: Thickness in pixels, at least 1.
        """
        if line_width < 1:
            return {"status": "error", "message": "line_width must be at least 1. Nothing was drawn."}
        problem = self._check_arguments([(x1, y1), (x2, y2)], colour)
        if problem is not None:
            return {"status": "error", "message": problem}
        self.drawing.line([(x1, y1), (x2, y2)], fill=colour, width=line_width)
        return {"status": "drawn", "message": f"Line from ({x1}, {y1}) to ({x2}, {y2}), {colour}."}

    def draw_polygon(self, points: list[list[int]], fill_colour: str,
                     outline_colour: str | None = None, outline_width: int = 1) -> dict:
        """Draw a filled shape through three or more corner points, joined in order.

        Args:
            points: Corners as [x, y] pairs, e.g. [[100, 20], [180, 180], [20, 180]] for a triangle.
            fill_colour: A colour name like 'green' or a hex code like '#228b22'.
            outline_colour: Optional border colour. Leave it out for no border.
            outline_width: Border thickness in pixels, used only with outline_colour.
        """
        if len(points) < 3 or any(len(point) != 2 for point in points) or outline_width < 1:
            return {"status": "error", "message": "Give at least 3 points, each as [x, y], and outline_width of at least 1. Nothing was drawn."}
        corner_points = [(point[0], point[1]) for point in points]
        for colour in (fill_colour, outline_colour):
            if colour is not None:
                problem = self._check_arguments(corner_points, colour)
                if problem is not None:
                    return {"status": "error", "message": problem}
        self.drawing.polygon(corner_points, fill=fill_colour, outline=outline_colour, width=outline_width)
        return {"status": "drawn", "message": f"Polygon with {len(points)} corners, {fill_colour}."}

    def draw_arc(self, x: int, y: int, width: int, height: int, start_angle: int, end_angle: int,
                 colour: str, line_width: int = 2) -> dict:
        """Draw part of an ellipse's outline, like a smile, a rainbow or a moon edge.

        Angles work like a clock: 0 is 12 o'clock, 90 is 3 o'clock, 180 is 6 o'clock,
        270 is 9 o'clock. The arc runs clockwise from start_angle to end_angle.

        Args:
            x: Left edge of the box around the full ellipse, in pixels.
            y: Top edge of the box around the full ellipse, in pixels.
            width: Box width in pixels.
            height: Box height in pixels.
            start_angle: Where the arc starts, in degrees on the clock.
            end_angle: Where the arc ends, in degrees on the clock.
            colour: A colour name like 'black' or a hex code like '#000000'.
            line_width: Thickness in pixels, at least 1.
        """
        corners, problem = self._check_box(x, y, width, height, [colour], line_width)
        if problem is not None:
            return {"status": "error", "message": problem}
        self.drawing.arc(corners, start=start_angle - 90, end=end_angle - 90, fill=colour, width=line_width)
        return {"status": "drawn", "message": f"Arc from {start_angle} to {end_angle} degrees in box ({x}, {y}), {width}x{height}, {colour}."}

    def erase_area(self, x: int, y: int, width: int, height: int) -> dict:
        """Erase a rectangle back to the blank canvas, removing everything drawn there.
        Use it to clear a mistake, then draw the correct shapes again.

        Args:
            x: Left edge in pixels, counted from the left of the canvas.
            y: Top edge in pixels, counted from the top of the canvas.
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
        """
        corners, problem = self._check_box(x, y, width, height, [self.background_colour])
        if problem is not None:
            return {"status": "error", "message": problem}
        self.drawing.rectangle(corners, fill=self.background_colour)
        return {"status": "erased", "message": f"Erased area at ({x}, {y}), {width}x{height}."}
