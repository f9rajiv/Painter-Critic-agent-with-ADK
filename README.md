# Painter and Critic with Google ADK

This project has two agents built with Google's Agent Development Kit (ADK) that work together to make a drawing. The Painter agent draws on a 200 x 200 canvas using drawing tools. The Critic agent looks at the actual image after each turn and gives feedback on what works, what should be changed and what to do next. One round is the Painter drawing and then the Critic reviewing. The rounds repeat until the Critic decides the drawing is finished, or until 30 rounds have been done. Every round is saved as an image so the progress can be seen.

I also added a small third agent at the start. You write what you want drawn, and this agent checks whether it is something that can be drawn before the Painter begins. If you do not write anything, the program draws the subject I chose.

**a sunset over the sea with a sailboat**

## How to run the code

You need Python 3.11 or newer. Check with `python3 --version` first. If it shows an older version, use a newer one in the first command below, for example `python3.12 -m venv .venv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import google.adk; print(google.adk.__version__)"
```

The last command should print 2.14.1. `requirements.txt` pins `google-adk==2.14.1`, `litellm==1.109.1` and everything they depend on. I generated it from `requirements.in` with `uv pip compile requirements.in -o requirements.txt`, so `requirements.in` is the short list I actually chose.

The model settings go in a `.env` file, which git ignores so the key never ends up in the repository.

```bash
cp .env.example .env
```

Fill in `LEHMUS_API_BASE`, `LEHMUS_API_KEY` and `LEHMUS_MODEL`. The model ID needs the `openai/` prefix so LiteLLM talks to the server in the OpenAI format. The Lehmus API only answers on the University network or VPN, and while I was working on this it was very slow to respond (around two minutes per reply), so the runs in this repository were made with an alternative endpoint serving the same Gemma 4 31B model. Only the values in `.env` change between the two.

To draw something, put the request in quotes.

```bash
python main.py "a cozy cabin in a snowy forest at dusk"
```

Running it without a request draws the default sunset.

```bash
python main.py
```

For quick tests you can lower the round limit. The Critic can still stop earlier.

```bash
python main.py "a red apple on a table" --rounds 3
```

The unit tests do not need the model or the network. They only need the `.env` file to exist, so run them after the `cp` step above. The placeholder values are enough.

```bash
python -m pytest
```

The three evaluation scripts do call the model and print PASS or FAIL.

```bash
python -m evals.e3_unrelated_prompt
python -m evals.e5_round_cap
python -m evals.e6_critic_judgement
```

Every run gets its own folder under `runs/`, named by the date and time and then the subject that was drawn, for example `2026-12-11_151351_a-man-skiing`. A refused request ends in `_refused`. Inside are `round_001.png`, `round_002.png` and so on, `final.png` (a copy of the last round) and `conversation_log.yaml` with the whole conversation between the agents. If the request is refused, there is only the log.

You will see a `DeprecationWarning` for `LoopAgent` and `SequentialAgent`. ADK 2.14.1 wants people to move to `Workflow`, but both are accepted by the requirements and the version is pinned. There is also one "No debug state for invocation" line per run from the logging plugin. It skips logging the very first user message because of the order in which it sets itself up, but the request still shows up in the first logged model call.

## Design choices

| File | What is in it |
| --- | --- |
| `main.py` | The default subject, the orchestration, the one runner call and `final.png` |
| `agents/shared.py` | The model, the shared canvas and the callback that shows the canvas to the model |
| `agents/request_checker.py` | The checker agent and the callback that starts or skips the drawing |
| `agents/painter.py` | The Painter, saving each round and noticing when nothing changed |
| `agents/critic.py` | The Critic, its feedback format, the JSON clean-up, the build log and the stop |
| `canvas.py` | The canvas and the six drawing tools, plain Python with no ADK |
| `tests/` | 23 unit tests |
| `evals/` | Three evaluations against the model |
| `runs/` | The runs I kept, see the observations below |

### Which design pattern and why

I used a loop pattern where one agent makes something and the other reviews it. The Painter and the Critic have to take turns for many rounds, and `LoopAgent` does exactly that. It repeats its agents in order, stops after `max_iterations`, and lets the Critic end it early.

The orchestration is all ADK. `main.py` calls the runner once with a `SequentialAgent` that runs the checker and then a `LoopAgent`. The loop holds the Painter and the Critic and has `max_iterations=30`. There is no Python loop calling the agents.

```
request_checker   reads the request once and answers drawable, subject, reason
painting_loop     stores the subject in state, or ends the run with the reason
  each round
    Painter       sees the canvas, draws with tools, the round image is saved
    Critic        sees the same canvas, answers in JSON, can end the loop
```

### The agents

All three agents use the same `LiteLlm` model. Each one gets the current canvas through a `before_model_callback` that adds the image just before the model call. That way the agents always see the latest picture, and the image is never stored in the conversation history. The image the model sees is enlarged three times with nearest-neighbour scaling so thin shapes are easier to see. The saved files stay at 200 x 200.

#### The checker

This agent has no tools and no image. It knows the drawing will be made of simple shapes on a small canvas, and it answers with three fields. `drawable` says whether the request describes something visible, `subject` is the request rewritten as a short subject ("draw me a cat pls" becomes "a cat") and `reason` is one sentence. A callback on the loop reads that answer. If the request is drawable, it puts the subject into session state, and if not, it returns a message instead, which makes ADK skip the whole loop.

#### The Painter

The Painter's instruction explains the coordinate system, where (0, 0) is the top-left corner, and how to work. Draw back to front, draw a hidden shape before the shape that covers it, never repaint the whole canvas, keep what the Critic said works and fix what it asked for. The subject, the Critic's last feedback and a short build log are filled into the instruction from state each round.

#### The Critic

The Critic has no tools at all, so it can look but not draw, and every turn has to end in a JSON answer with `what_works`, `what_to_change`, `next_step` and `finished`. ADK checks that answer against a Pydantic `output_schema` and stores it in state with `output_key`, which is where the Painter picks it up next round. The picture only counts as finished when every part of the subject is there, things are layered correctly and there is no visible mistake left. Style polish like gradients or extra detail is not allowed to block it. After the Critic's turn an `after_agent_callback` reads `finished`, and if it is true it sets ADK's `escalate`, which ends the loop.

None of the instructions mention any particular subject. Everything about the picture comes in through `{subject}`, which is why the same code could draw a cabin and a skier without changes.

## Which tools and why

| Tool | What it draws |
| --- | --- |
| `draw_rectangle(x, y, width, height, fill_colour, ...)` | A filled box, good for backgrounds and walls |
| `draw_ellipse(x, y, width, height, fill_colour, ...)` | A filled ellipse or circle inside a box, for suns and heads |
| `draw_line(x1, y1, x2, y2, colour, line_width)` | A straight line, for masts, limbs and thin details |
| `draw_polygon(points, fill_colour, ...)` | A filled shape through a list of `[x, y]` points, for sails, roofs and trees |
| `draw_arc(x, y, width, height, start_angle, end_angle, colour, line_width)` | Part of an ellipse outline, with angles read like a clock |
| `erase_area(x, y, width, height)` | Paints a box back to the background colour |

I went with one shape per call because a single pixel tool would barely change anything per call and a "draw the whole scene" tool would hide everything inside one big argument. Rectangles and ellipses take a corner and a size since that is how people usually describe a box. Arcs use clock positions because the model kept mixing up which way the angles go. Each tool returns a status and a message. A bad colour, a zero size or a shape completely off the canvas gives an error message and leaves the canvas alone, so the model can correct itself. Shapes that only partly leave the canvas are simply cropped.

## Design decisions I changed along the way

Before writing the agents I tried four small test scripts. They showed me that the model can answer, call a tool and see a picture through ADK.

The next thing I learned was how the Critic's feedback should reach the Painter. In ADK 2.14.1, when one agent reads what another agent said, it gets it as a quote with a note saying it is not an instruction. So the Painter was reading the feedback but not really following it. I moved the feedback into session state and put it straight into the Painter's own instruction, and after that it did what the Critic asked.

Then there was the chat history. At first every model call sent the whole conversation from the start. By round 3 that was already 38 messages, and it would keep growing every round. I switched both agents to `include_contents="none"`, so each call only sends the current turn. That kept the calls small, but the agents became forgetful. In one long cabin run the Painter painted over the whole picture in round 12 and lost almost everything it had made. After that the Critic asked for a door three different times, because nobody remembered the door was there before. To fix it I added two things. One is a short build log in state with the Critic's last ten requests, and both agents see it. The other is a rule that the Painter must never paint over the whole canvas. The next longer cabin run went six rounds and nothing was asked for twice.

Stopping the loop took me the most tries. The requirements mention ADK's `exit_loop` tool, so I started with that. The first problem was that the Critic would write that the picture was complete but then forget to call the tool, so the run just kept going. I added a `finished` field to its answer for that. Later the opposite happened. Three runs in a row stopped very early through `exit_loop`, even though the Critic had just pointed out problems that were still in the picture. I added a line to the instruction about when to use the tool, and it did not change anything. So I removed the tool from the Critic. Now my callback reads `finished` and sets ADK's `escalate` itself, which is the same signal `exit_loop` sends inside ADK. One small thing took me a while to figure out here. In this ADK version a callback that runs after an agent only creates an event if it also changes state. Without that, the stop signal just gets lost. So the stop callback also saves `critic_finished` in state.

The Critic was also too strict at first. I drew a correct sunset myself and showed it to the Critic, and it still said not finished every time, because it could always think of something nicer to add. I changed the wording of its rules three times. After that it accepted the correct picture 3 out of 3 times, and it still never accepted a blank or half-finished one.

One run crashed because the Critic wrote a random word in front of its JSON answer. Now a small callback runs right after the model answers and keeps only the part from the first `{` to the last `}`.

In another run the Critic got stuck. It asked fourteen times for a line that was already there, and the last seven pictures were exactly the same. Now after each Painter turn the code makes a short fingerprint of the canvas pixels and compares it with the one from the round before. If nothing changed, the Critic gets a note saying so and is asked to choose something else or finish.

## Tests and evaluations

There are 23 unit tests that run without the model. 12 check the drawing tools pixel by pixel, including bad arguments. The rest cover the stop rule, the JSON clean-up, the build log, the stall detection and the run folder names.

The evaluations use the real model.

| Evaluation | What it does | Result |
| --- | --- | --- |
| E3 | Starts with "who are you" while a subject is already set | PASS twice, drawing started in round 1 |
| E5 | Uses a Critic that cannot stop, with a cap of 3 rounds | PASS, exactly three images |
| E6 | Shows the Critic a blank, a half-done and a correct finished picture | PASS 3 of 3 with the final Critic |

Without a subject already set, "who are you" goes to the checker like any request, and it was refused with a reason (run `2026-12-11_144139_refused`).

## Observations on the Painter's output images

I kept these runs because each one shows something different. The older ones were made before some of the fixes above, so the last column says which version of the code produced them.

| Folder | Request | Rounds | How it ended | Code version |
| --- | --- | --- | --- | --- |
| `2026-12-11_144139_refused` | who are you | 0 | Refused by the checker | Final checker |
| `2026-12-11_144453_a-sunset-over-the-sea-with-a-sailboat` | default sunset | 2 | `exit_loop` | Before the build log, still with `exit_loop` |
| `2026-12-11_144603_a-cozy-cabin-in-a-snowy-forest-at-dusk` | a cozy cabin in a snowy forest at dusk | 26 | `finished` | Before the build log |
| `2026-12-11_150654_a-cozy-cabin-in-a-snowy-forest-at-dusk` | the same cabin | 3 | `exit_loop`, moon still broken | Build log, still with `exit_loop` |
| `2026-12-11_151106_a-cozy-cabin-in-a-snowy-forest-at-dusk` | the same cabin | 6 | `finished` | Final, before stall detection |
| `2026-12-11_151351_a-man-skiing` | i want to draw a man sking | 30 | Round limit | Final, before stall detection |
| `2026-12-11_152011_a-man-skiing` | the same skier | 2 | `finished` | Final |
| `2026-12-11_152330_a-sunset-over-the-sea-with-a-sailboat` | default sunset | 4 | `finished` | Final |

### What went well

The basic back and forth works. Nearly every round the Painter did exactly what the Critic asked, whether that was adding a door, attaching a sail, adding ski poles or making the windows glow. The 26-round cabin is the clearest example, it goes from dark blocks to trees, a roof, a chimney, snow and a door over its first eleven rounds. The checker understood "i want to draw a man sking" as "a man skiing" and politely refused "who are you". And the agents managed subjects I never tuned them for, which was the point of keeping the instructions free of any subject.

### What went wrong

In every sunset run the Painter drew the whole sun on top of the sea instead of letting it sink behind the horizon, and the Critic usually let that pass. A general rule about drawing hidden shapes first did not fix it. The Critic sometimes sees mistakes that are not there, a mast "floating" or a gap in a line that is already solid, and in the skier run it spent fourteen rounds on such a gap. Before the build log the Painter once painted over its own picture and lost most of it. Before I removed `exit_loop` the Critic used it to end runs with obvious faults still visible. The eraser paints white, so early on erasing on a coloured background left white boxes until I told the Painter to paint over mistakes instead. Results also vary a lot from run to run. The same cabin request took 26, 3 and 6 rounds, and the skier 30 and then 2. With basic shapes on a 200 x 200 canvas the pictures stay simple and flat.

## Known limits

`LoopAgent` and `SequentialAgent` are deprecated in this ADK version, though the requirements list them as accepted. The stall detection has only been exercised by unit tests. Because runs vary so much, one run says little about how the system usually behaves. A Critic reply with JSON that is broken on the inside, not just surrounded by extra text, would still end the run, although it never happened. The `.env` variable names still say `LEHMUS` even when they point at the other endpoint.
