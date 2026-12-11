"""Unit tests for canvas.py. No ADK and no model, only pixels (evals E1 and E2)."""
import io

from PIL import Image

from canvas import Canvas

WHITE = (255, 255, 255)
RED = (255, 0, 0)


def test_new_canvas_is_white_and_200_by_200():
    canvas = Canvas()
    assert canvas.image.size == (200, 200)
    assert canvas.image.getpixel((0, 0)) == WHITE


def test_rectangle_paints_exact_pixels():
    canvas = Canvas()
    result = canvas.draw_rectangle(x=10, y=20, width=5, height=3, fill_colour="red")
    assert result["status"] == "drawn"
    assert canvas.image.getpixel((10, 20)) == RED    # top-left corner
    assert canvas.image.getpixel((14, 22)) == RED    # bottom-right: x+width-1, y+height-1
    assert canvas.image.getpixel((15, 22)) == WHITE  # one pixel past the right edge
    assert canvas.image.getpixel((14, 23)) == WHITE  # one pixel past the bottom edge


def test_rectangle_partly_off_canvas_is_cropped():
    canvas = Canvas()
    result = canvas.draw_rectangle(x=190, y=190, width=50, height=50, fill_colour="red")
    assert result["status"] == "drawn"
    assert canvas.image.getpixel((199, 199)) == RED


def test_unknown_colour_draws_nothing():
    canvas = Canvas()
    pixels_before = canvas.image.tobytes()
    result = canvas.draw_rectangle(x=10, y=10, width=5, height=5, fill_colour="sunset-ish")
    assert result["status"] == "error"
    assert "sunset-ish" in result["message"]
    assert canvas.image.tobytes() == pixels_before


def test_bad_size_and_far_away_points_draw_nothing():
    canvas = Canvas()
    pixels_before = canvas.image.tobytes()
    assert canvas.draw_rectangle(x=10, y=10, width=0, height=5, fill_colour="red")["status"] == "error"
    assert canvas.draw_rectangle(x=250, y=10, width=5, height=5, fill_colour="red")["status"] == "error"
    assert canvas.draw_rectangle(x=999, y=10, width=5, height=5, fill_colour="red")["status"] == "error"
    assert canvas.image.tobytes() == pixels_before


def test_ellipse_fills_centre_but_not_box_corner():
    canvas = Canvas()
    assert canvas.draw_ellipse(x=50, y=50, width=100, height=100, fill_colour="red")["status"] == "drawn"
    assert canvas.image.getpixel((99, 99)) == RED     # centre of the circle
    assert canvas.image.getpixel((50, 50)) == WHITE   # box corner is outside the circle
    assert canvas.image.getpixel((150, 99)) == WHITE  # one past the right edge


def test_line_paints_both_ends_and_nothing_beside_it():
    canvas = Canvas()
    assert canvas.draw_line(x1=10, y1=10, x2=50, y2=10, colour="red", line_width=1)["status"] == "drawn"
    assert canvas.image.getpixel((10, 10)) == RED
    assert canvas.image.getpixel((50, 10)) == RED
    assert canvas.image.getpixel((30, 12)) == WHITE


def test_polygon_fills_triangle_and_rejects_bad_points():
    canvas = Canvas()
    assert canvas.draw_polygon(points=[[100, 20], [180, 180], [20, 180]], fill_colour="red")["status"] == "drawn"
    assert canvas.image.getpixel((100, 120)) == RED   # inside the triangle
    assert canvas.image.getpixel((10, 10)) == WHITE   # outside it
    pixels_before = canvas.image.tobytes()
    assert canvas.draw_polygon(points=[[1, 1], [5, 5]], fill_colour="red")["status"] == "error"
    assert canvas.draw_polygon(points=[[1, 1], [5], [9, 9]], fill_colour="red")["status"] == "error"
    assert canvas.image.tobytes() == pixels_before


def test_arc_uses_clock_angles():
    canvas = Canvas()
    result = canvas.draw_arc(x=50, y=50, width=100, height=100, start_angle=0, end_angle=90, colour="red")
    assert result["status"] == "drawn"
    assert canvas.image.getpixel((100, 50)) == RED    # 12 o'clock is on the arc
    assert canvas.image.getpixel((100, 149)) == WHITE # 6 o'clock is not
    assert canvas.image.getpixel((50, 100)) == WHITE  # 9 o'clock is not


def test_enlarged_png_keeps_exact_pixels():
    canvas = Canvas()
    canvas.draw_rectangle(x=10, y=10, width=1, height=1, fill_colour="red")
    enlarged = Image.open(io.BytesIO(canvas.to_png_bytes(scale=3)))
    assert enlarged.size == (600, 600)
    for x in (30, 31, 32):
        assert enlarged.getpixel((x, 30)) == RED   # pixel (10, 10) became a 3x3 block
    assert enlarged.getpixel((33, 30)) == WHITE    # the block stops there, no blur
    assert canvas.image.size == (200, 200)         # the real canvas is unchanged


def test_reset_wipes_the_same_canvas():
    canvas = Canvas()
    draw_tool = canvas.draw_rectangle            # tool tied to this canvas, like the Painter's
    draw_tool(x=0, y=0, width=10, height=10, fill_colour="red")
    canvas.reset()
    assert canvas.image.getpixel((0, 0)) == WHITE  # wiped
    draw_tool(x=0, y=0, width=10, height=10, fill_colour="red")
    assert canvas.image.getpixel((0, 0)) == RED    # the old tool still draws on the same canvas


def test_erase_area_restores_background_only_inside_the_box():
    canvas = Canvas()
    canvas.draw_rectangle(x=0, y=0, width=50, height=50, fill_colour="red")
    assert canvas.erase_area(x=10, y=10, width=10, height=10)["status"] == "erased"
    assert canvas.image.getpixel((10, 10)) == WHITE   # inside the erased box
    assert canvas.image.getpixel((19, 19)) == WHITE   # its last pixel
    assert canvas.image.getpixel((20, 20)) == RED     # just outside: untouched
    assert canvas.image.getpixel((5, 5)) == RED       # elsewhere: untouched
