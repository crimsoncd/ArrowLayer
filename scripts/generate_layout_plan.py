#!/usr/bin/env python3
"""Generate a multi-layer illustration JSON plan with an OpenRouter LLM."""

import argparse
import base64
import json
import mimetypes
import os
import random
import re
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "Illustration_Layout_Planner.txt"
DEFAULT_BRIEFS = (
    "Create a conceptual editorial illustration about the collaboration between artificial intelligence and humans in sustainable agriculture.",
    "Create a conceptual editorial illustration of a midnight library where books grow into trees and readers harvest stories.",
    "Create a conceptual editorial illustration about urban beekeepers tending rooftop hives above a stalled traffic jam.",
    "Create a conceptual editorial illustration of a gardener teaching a small robot to prune an oversized bonsai.",
    "Create a conceptual editorial illustration about migratory birds navigating a city of wind turbines.",
    "Create a conceptual editorial illustration of an astronomer and a child assembling a constellation from fallen stars.",
    "Create a conceptual editorial illustration about traditional potters and generative design shaping clay vessels together.",
    "Create a conceptual editorial illustration of a traveling puppet theater staged inside a vintage train car.",
    "Create a conceptual editorial illustration about deep-sea farmers cultivating glowing kelp beside a research submarine.",
    "Create a conceptual editorial illustration of a chess match between a clockmaker and an automaton in a sunlit workshop.",
    "Create a conceptual editorial illustration about neighbors turning a vacant lot into a terraced community garden.",
    "Create a conceptual editorial illustration of a painter and a sketching partner sharing one oversized brush.",
    "Create a conceptual editorial illustration about drones and firefighters protecting a hillside orchard.",
    "Create a conceptual editorial illustration of a musician tuning a solar-powered organ in a desert observatory.",
    "Create a conceptual editorial illustration about a lighthouse keeper and a robot maintaining a beacon during a storm.",
    "Create a conceptual editorial illustration of a classroom where students build miniature bridges over a toy river.",
    "Create a conceptual editorial illustration about a floating lantern market guiding boats through a foggy harbor.",
    "Create a conceptual editorial illustration of weavers turning fiber-optic threads into a tapestry of a city skyline.",
)
ROOT_KEYS = {"file_name", "description", "layout", "global_style"}
STYLE_KEYS = {"color_scheme", "mood"}
LAYER_KEYS = {"order", "name", "bbox", "description", "directions", "direction_status"}
DIRECTION_KEYS = {"name", "tail", "head"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    brief = parser.add_mutually_exclusive_group()
    brief.add_argument("--brief", help="Creative brief text. Randomly chosen if omitted.")
    brief.add_argument("--brief-file", type=Path, help="Path to a file containing the brief.")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--file-name", default=None, help="File name to preserve in the plan.")
    parser.add_argument("--reference-image", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", default="tencent/hy4.1-flash")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key", default=None, help="Defaults to $OPENROUTER_API_KEY.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--max-retries", type=int, default=1)
    return parser.parse_args()


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_point(point) -> bool:
    return (
        isinstance(point, list)
        and len(point) == 2
        and all(is_int(v) and 0 <= v <= 1000 for v in point)
    )


def check_bbox(bbox) -> bool:
    return (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(is_int(v) and 0 <= v <= 1000 for v in bbox)
        and bbox[0] < bbox[2]
        and bbox[1] < bbox[3]
    )


def validate_plan(plan) -> None:
    if not isinstance(plan, dict) or set(plan) != ROOT_KEYS:
        raise ValueError("root must be an object with exactly file_name, description, layout, global_style")
    if not isinstance(plan["file_name"], str) or not isinstance(plan["description"], str):
        raise ValueError("file_name and description must be strings")
    style = plan["global_style"]
    if not isinstance(style, dict) or set(style) != STYLE_KEYS:
        raise ValueError("global_style must have exactly color_scheme and mood")
    if not all(isinstance(style[key], str) for key in STYLE_KEYS):
        raise ValueError("global_style values must be strings")
    layout = plan["layout"]
    if not isinstance(layout, list) or not layout:
        raise ValueError("layout must be a nonempty array")
    names = set()
    for index, layer in enumerate(layout):
        if not isinstance(layer, dict) or set(layer) != LAYER_KEYS:
            raise ValueError(f"layer {index} must have exactly the six required keys")
        if layer["order"] != index or not is_int(layer["order"]):
            raise ValueError(f"layer {index} has invalid order")
        if not isinstance(layer["name"], str) or not layer["name"] or layer["name"] in names:
            raise ValueError(f"layer {index} has a missing or duplicate name")
        names.add(layer["name"])
        if not isinstance(layer["description"], str):
            raise ValueError(f"layer {index} description must be a string")
        bbox = layer["bbox"]
        if not check_bbox(bbox):
            raise ValueError(f"layer {index} has an invalid bbox")
        directions = layer["directions"]
        status = layer["direction_status"]
        if status not in {"background", "non_directional", "ok"}:
            raise ValueError(f"layer {index} has an invalid direction_status")
        if not isinstance(directions, list):
            raise ValueError(f"layer {index} directions must be an array")
        if index == 0:
            if bbox != [0, 0, 1000, 1000] or directions or status != "background":
                raise ValueError("layer 0 must be a full-canvas background with no directions")
        elif status == "non_directional" and directions:
            raise ValueError(f"layer {index} is non_directional but has directions")
        elif status == "ok" and not directions:
            raise ValueError(f"layer {index} is ok but has no directions")
        elif status == "background":
            raise ValueError(f"layer {index} must not use background status")
        for direction in directions:
            if not isinstance(direction, dict) or set(direction) != DIRECTION_KEYS:
                raise ValueError(f"layer {index} direction must have exactly name, tail, head")
            if not isinstance(direction["name"], str) or not direction["name"]:
                raise ValueError(f"layer {index} direction has an invalid name")
            for key in ("tail", "head"):
                point = direction[key]
                if not check_point(point):
                    raise ValueError(f"layer {index} direction {key} is out of range")
                if not (bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]):
                    raise ValueError(f"layer {index} direction {key} lies outside its bbox")


def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start : end + 1])


def image_content(path: Path) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def build_brief(args: argparse.Namespace) -> tuple[str, str]:
    random_theme = args.brief is None and args.brief_file is None
    if random_theme:
        brief = random.choice(DEFAULT_BRIEFS)
    elif args.brief is not None:
        brief = args.brief
    else:
        brief = args.brief_file.read_text(encoding="utf-8")
    brief = brief.strip()
    match = re.search(r"(?im)^\s*file[ _-]?name\s*:\s*(\S+)", brief)
    detected = match.group(1) if match else None
    if detected is not None and args.file_name is not None:
        brief = re.sub(r"(?im)^\s*file[ _-]?name\s*:\s*\S+[ \t]*\n?", "", brief).strip()
        detected = None
    if args.file_name is not None:
        file_name = args.file_name
    else:
        file_name = detected or (f"{random.randint(1, 999):03d}.png" if random_theme else "001.png")
    if detected is None:
        brief += f"\n\nfile_name: {file_name}"
    return brief, file_name


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY or pass --api-key")
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    brief, file_name = build_brief(args)

    user_content = [{"type": "text", "text": brief}]
    if args.reference_image is not None:
        user_content.append(image_content(args.reference_image))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    extra_body = {"reasoning": {"enabled": True}} if not args.no_reasoning else None
    client = OpenAI(base_url=args.base_url, api_key=api_key)

    plan = None
    error = None
    for attempt in range(args.max_retries + 1):
        kwargs = {"model": args.model, "messages": messages}
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        if args.temperature is not None:
            kwargs["temperature"] = args.temperature
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        content = message.content or ""
        print(f"Attempt {attempt + 1}: received {len(content)} characters", flush=True)
        try:
            plan = extract_json(content)
            plan["file_name"] = file_name
            validate_plan(plan)
            error = None
            break
        except (ValueError, json.JSONDecodeError) as exc:
            error = exc
            if attempt == args.max_retries:
                break
            assistant_message = message.model_dump(exclude_none=True)
            assistant_message["content"] = content
            messages.append(assistant_message)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"The previous JSON failed validation: {exc}. "
                        "Return only one corrected valid JSON object."
                    ),
                }
            )
    if plan is None or error is not None:
        raise SystemExit(f"Failed to produce a valid plan: {error}")

    output = args.output or ROOT / "outputs" / "layout_plans" / f"{Path(file_name).stem}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {file_name} plan to {output}", flush=True)


if __name__ == "__main__":
    main()
