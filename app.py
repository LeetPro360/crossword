import json
import random
import re
import sys
import textwrap
import threading
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageDraw, ImageFont


def runtime_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


BASE_DIR = runtime_base_dir()
RESOURCE_DIR = resource_dir()
TEMPLATES_DIR = RESOURCE_DIR / "templates"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
app = Flask(__name__, template_folder=str(TEMPLATES_DIR))


@dataclass(frozen=True)
class WordEntry:
    answer: str
    clue: str


@dataclass(frozen=True)
class Placement:
    word_index: int
    x: int
    y: int
    horizontal: bool


def sanitize_answer(answer: str) -> str:
    cleaned = re.sub(r"[^A-Za-z]", "", answer or "").upper()
    return cleaned


def normalize_entries(raw_entries: List[Dict[str, str]]) -> List[WordEntry]:
    entries: List[WordEntry] = []
    seen = set()
    for raw in raw_entries:
        answer = sanitize_answer((raw or {}).get("answer", ""))
        clue = ((raw or {}).get("clue", "") or "").strip()
        if len(answer) < 2 or not clue:
            continue
        if answer in seen:
            continue
        seen.add(answer)
        entries.append(WordEntry(answer=answer, clue=clue))
    return entries


def iter_word_cells(p: Placement, word: str):
    for i, ch in enumerate(word):
        x = p.x + i if p.horizontal else p.x
        y = p.y if p.horizontal else p.y + i
        yield x, y, ch, i


def occupied_cells(placements: List[Placement], entries: List[WordEntry]) -> Dict[Tuple[int, int], str]:
    occ: Dict[Tuple[int, int], str] = {}
    for p in placements:
        word = entries[p.word_index].answer
        for x, y, ch, _ in iter_word_cells(p, word):
            occ[(x, y)] = ch
    return occ


def crossing_cells(placements: List[Placement], entries: List[WordEntry]) -> Dict[Tuple[int, int], int]:
    counts: Dict[Tuple[int, int], int] = {}
    for p in placements:
        word = entries[p.word_index].answer
        for x, y, _, _ in iter_word_cells(p, word):
            counts[(x, y)] = counts.get((x, y), 0) + 1
    return counts


def bounds_for_placements(placements: List[Placement], entries: List[WordEntry]) -> Tuple[int, int, int, int]:
    xs = []
    ys = []
    for p in placements:
        w = entries[p.word_index].answer
        for x, y, _, _ in iter_word_cells(p, w):
            xs.append(x)
            ys.append(y)
    return min(xs), max(xs), min(ys), max(ys)


def is_valid_placement(new_p: Placement, placements: List[Placement], entries: List[WordEntry]) -> Tuple[bool, int]:
    occ = occupied_cells(placements, entries)
    overlap_count = 0
    word = entries[new_p.word_index].answer

    for x, y, ch, idx in iter_word_cells(new_p, word):
        existing = occ.get((x, y))
        if existing is not None:
            if existing != ch:
                return False, 0
            overlap_count += 1
        else:
            # Prevent side touching on non-crossing cells.
            if new_p.horizontal:
                if occ.get((x, y - 1)) is not None or occ.get((x, y + 1)) is not None:
                    return False, 0
            else:
                if occ.get((x - 1, y)) is not None or occ.get((x + 1, y)) is not None:
                    return False, 0

        # Same orientation overlap by sharing more than one cell is invalid.
        for p in placements:
            if p.horizontal != new_p.horizontal:
                continue
            other_word = entries[p.word_index].answer
            for ox, oy, _, _ in iter_word_cells(p, other_word):
                if (ox, oy) == (x, y) and existing is not None:
                    return False, 0

    # End caps must be empty.
    if new_p.horizontal:
        before = (new_p.x - 1, new_p.y)
        after = (new_p.x + len(word), new_p.y)
    else:
        before = (new_p.x, new_p.y - 1)
        after = (new_p.x, new_p.y + len(word))

    if occ.get(before) is not None or occ.get(after) is not None:
        return False, 0

    return True, overlap_count


def score_layout(placements: List[Placement], entries: List[WordEntry]) -> int:
    if not placements:
        return -10**9

    occ_counts = crossing_cells(placements, entries)
    overlap = sum(1 for count in occ_counts.values() if count > 1)
    min_x, max_x, min_y, max_y = bounds_for_placements(placements, entries)
    area = (max_x - min_x + 1) * (max_y - min_y + 1)
    placed = len(placements)

    return placed * 10000 + overlap * 120 - area * 2


def candidate_positions(word_index: int, placements: List[Placement], entries: List[WordEntry]) -> List[Placement]:
    if not placements:
        return [Placement(word_index=word_index, x=0, y=0, horizontal=True)]

    candidates: List[Placement] = []
    word = entries[word_index].answer

    for placed in placements:
        placed_word = entries[placed.word_index].answer
        for i, ch1 in enumerate(word):
            for j, ch2 in enumerate(placed_word):
                if ch1 != ch2:
                    continue
                if placed.horizontal:
                    x = placed.x + j
                    y = placed.y - i
                    candidates.append(Placement(word_index=word_index, x=x, y=y, horizontal=False))
                else:
                    x = placed.x - i
                    y = placed.y + j
                    candidates.append(Placement(word_index=word_index, x=x, y=y, horizontal=True))

    # Also allow free placement near current bounds as fallback.
    min_x, max_x, min_y, max_y = bounds_for_placements(placements, entries)
    for x in range(min_x - 2, max_x + 3):
        for y in range(min_y - 2, max_y + 3):
            candidates.append(Placement(word_index=word_index, x=x, y=y, horizontal=bool((x + y) % 2)))

    unique = list({(c.word_index, c.x, c.y, c.horizontal): c for c in candidates}.values())
    random.shuffle(unique)
    return unique


def generate_layout(entries: List[WordEntry], attempts: int = 220) -> List[Placement]:
    indices = list(range(len(entries)))
    if not indices:
        return []

    best_layout: List[Placement] = []
    best_score = -10**9

    for _ in range(attempts):
        order = indices[:]
        random.shuffle(order)
        order.sort(key=lambda i: len(entries[i].answer), reverse=True)

        layout: List[Placement] = [Placement(word_index=order[0], x=0, y=0, horizontal=True)]

        for idx in order[1:]:
            best_for_word: Optional[Placement] = None
            best_word_score = -10**9

            for candidate in candidate_positions(idx, layout, entries):
                valid, overlap = is_valid_placement(candidate, layout, entries)
                if not valid:
                    continue

                test_layout = layout + [candidate]
                score = score_layout(test_layout, entries) + overlap * 300
                if score > best_word_score:
                    best_word_score = score
                    best_for_word = candidate

            if best_for_word is not None:
                layout.append(best_for_word)

        current_score = score_layout(layout, entries)
        if current_score > best_score:
            best_score = current_score
            best_layout = layout

    return normalize_layout(best_layout, entries)


def normalize_layout(placements: List[Placement], entries: List[WordEntry]) -> List[Placement]:
    if not placements:
        return placements
    min_x, _, min_y, _ = bounds_for_placements(placements, entries)
    return [
        Placement(
            word_index=p.word_index,
            x=p.x - min_x,
            y=p.y - min_y,
            horizontal=p.horizontal,
        )
        for p in placements
    ]


def clue_metadata(placements: List[Placement], entries: List[WordEntry]):
    starts = sorted(placements, key=lambda p: (p.y, p.x, 0 if p.horizontal else 1))
    numbering: Dict[Tuple[int, int], int] = {}
    next_num = 1
    across = []
    down = []

    for p in starts:
        key = (p.x, p.y)
        if key not in numbering:
            numbering[key] = next_num
            next_num += 1

        number = numbering[key]
        item = {
            "number": number,
            "answer": entries[p.word_index].answer,
            "clue": entries[p.word_index].clue,
            "x": p.x,
            "y": p.y,
            "horizontal": p.horizontal,
            "length": len(entries[p.word_index].answer),
        }
        if p.horizontal:
            across.append(item)
        else:
            down.append(item)

    across.sort(key=lambda x: x["number"])
    down.sort(key=lambda x: x["number"])
    return numbering, across, down


def draw_crossword(placements: List[Placement], entries: List[WordEntry], path: Path, show_answers: bool):
    occ = occupied_cells(placements, entries)
    numbering, across, down = clue_metadata(placements, entries)

    if not occ:
        img = Image.new("RGB", (900, 600), "white")
        img.save(path)
        return

    min_x = min(x for x, _ in occ)
    max_x = max(x for x, _ in occ)
    min_y = min(y for _, y in occ)
    max_y = max(y for _, y in occ)
    width = max_x - min_x + 1
    height = max_y - min_y + 1

    cell = 46
    margin = 24
    clues_width = 540
    image_w = margin * 3 + width * cell + clues_width
    image_h = max(margin * 3 + height * cell, 700)

    img = Image.new("RGB", (image_w, image_h), "white")
    draw = ImageDraw.Draw(img)

    font = ImageFont.load_default()

    offset_x = margin
    offset_y = margin

    for y in range(height):
        for x in range(width):
            gx = x + min_x
            gy = y + min_y
            left = offset_x + x * cell
            top = offset_y + y * cell
            right = left + cell
            bottom = top + cell

            if (gx, gy) not in occ:
                draw.rectangle([left, top, right, bottom], fill=(30, 30, 30), outline=(200, 200, 200))
                continue

            draw.rectangle([left, top, right, bottom], fill="white", outline="black", width=2)

            num = numbering.get((gx, gy))
            if num is not None:
                draw.text((left + 3, top + 2), str(num), fill="black", font=font)

            if show_answers:
                ch = occ[(gx, gy)]
                tw, th = draw.textbbox((0, 0), ch, font=font)[2:4]
                cx = left + (cell - tw) // 2
                cy = top + (cell - th) // 2 + 5
                draw.text((cx, cy), ch, fill=(10, 10, 10), font=font)

    clues_x = offset_x + width * cell + margin
    draw.text((clues_x, offset_y), "Across", fill="black", font=font)

    y_cursor = offset_y + 22
    for c in across:
        line = f"{c['number']}. {c['clue']} ({c['length']})"
        for wrapped in textwrap.wrap(line, width=44):
            draw.text((clues_x, y_cursor), wrapped, fill="black", font=font)
            y_cursor += 16
        y_cursor += 4

    y_cursor += 10
    draw.text((clues_x, y_cursor), "Down", fill="black", font=font)
    y_cursor += 22

    for c in down:
        line = f"{c['number']}. {c['clue']} ({c['length']})"
        for wrapped in textwrap.wrap(line, width=44):
            draw.text((clues_x, y_cursor), wrapped, fill="black", font=font)
            y_cursor += 16
        y_cursor += 4

    img.save(path)


def write_playable_html(placements: List[Placement], entries: List[WordEntry], path: Path):
    occ = occupied_cells(placements, entries)
    numbering, across, down = clue_metadata(placements, entries)

    if not occ:
        path.write_text("<html><body><h1>No puzzle generated.</h1></body></html>", encoding="utf-8")
        return

    max_x = max(x for x, _ in occ)
    max_y = max(y for _, y in occ)

    puzzle_data = {
        "width": max_x + 1,
        "height": max_y + 1,
        "cells": [{"x": x, "y": y, "ch": ch} for (x, y), ch in occ.items()],
        "numbers": [{"x": x, "y": y, "n": n} for (x, y), n in numbering.items()],
        "across": across,
        "down": down,
    }

    html = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Crossword Challenge</title>
  <link rel=\"preconnect\" href=\"https://fonts.googleapis.com\">
  <link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>
  <link href=\"https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Space+Grotesk:wght@400;500;700&display=swap\" rel=\"stylesheet\">
  <style>
    :root {{
      --bg-a: #080f1f;
      --bg-b: #132441;
      --panel: rgba(12, 24, 44, 0.84);
      --line: rgba(120, 145, 186, 0.28);
      --ink: #ebf3ff;
      --muted: #9fb0ca;
      --glow: #36d2c8;
      --focus: #62b0ff;
      --good: #4ae28d;
      --bad: #ff8585;
      --grid-dark: #0f192b;
      --grid-empty: #0a1220;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: "Space Grotesk", "Outfit", sans-serif;
      background:
        radial-gradient(900px 520px at 0% 0%, rgba(54, 210, 200, 0.18), transparent 52%),
        radial-gradient(980px 420px at 100% 4%, rgba(98, 176, 255, 0.22), transparent 55%),
        linear-gradient(145deg, var(--bg-a), var(--bg-b));
    }}
    .mesh {{
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image: linear-gradient(to right, rgba(255,255,255,0.03) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.03) 1px, transparent 1px);
      background-size: 40px 40px;
      mask-image: radial-gradient(circle at center, black 20%, transparent 95%);
      opacity: 0.5;
    }}
    .wrap {{
      max-width: 1280px;
      margin: 24px auto;
      padding: 16px;
      display: grid;
      grid-template-columns: 1fr 420px;
      gap: 18px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      backdrop-filter: blur(8px);
      box-shadow: 0 20px 45px rgba(0,0,0,0.35);
      animation: rise 0.4s ease-out;
    }}
    @keyframes rise {{
      from {{ transform: translateY(10px); opacity: 0; }}
      to {{ transform: translateY(0); opacity: 1; }}
    }}
    h2, h3 {{
      margin: 0 0 10px;
      font-family: "Outfit", sans-serif;
      letter-spacing: 0.02em;
    }}
    .sub {{
      margin: 4px 0 14px;
      color: var(--muted);
      font-size: 14px;
    }}
    .grid {{
      display: grid;
      gap: 2px;
      width: max-content;
      background: rgba(130, 155, 196, 0.22);
      border: 1px solid rgba(130, 155, 196, 0.25);
      border-radius: 12px;
      padding: 6px;
    }}
    .cell {{
      width: 36px;
      height: 36px;
      border-radius: 6px;
      background: var(--grid-empty);
      position: relative;
      transition: transform 0.14s ease, box-shadow 0.14s ease;
    }}
    .cell.active {{
      background: linear-gradient(160deg, #ffffff, #eaf1ff);
      box-shadow: inset 0 0 0 1px rgba(34, 61, 97, 0.2);
    }}
    .cell.active.filled {{
      box-shadow: inset 0 0 0 1px rgba(74, 128, 198, 0.4), 0 0 0 1px rgba(74, 128, 198, 0.2);
    }}
    .num {{
      position: absolute;
      top: 1px;
      left: 3px;
      font-size: 10px;
      color: #243753;
      font-weight: 700;
    }}
    .char {{
      position: absolute;
      left: 50%;
      top: 50%;
      transform: translate(-50%, -43%);
      font-size: 19px;
      color: #0f2b4d;
      font-weight: 700;
      opacity: 0;
      transition: opacity 0.12s ease;
      user-select: none;
    }}
    .clue-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
    }}
    .hint {{
      color: var(--muted);
      font-size: 12px;
    }}
    .clue-list {{
      display: grid;
      gap: 8px;
      margin-bottom: 16px;
    }}
    .clue-row {{
      display: grid;
      grid-template-columns: 1fr 168px;
      align-items: center;
      gap: 10px;
      border: 1px solid var(--line);
      background: rgba(8, 17, 31, 0.66);
      border-radius: 12px;
      padding: 9px;
      transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
    }}
    .clue-row.correct {{
      border-color: rgba(74, 226, 141, 0.6);
      background: rgba(13, 52, 36, 0.45);
      box-shadow: inset 0 0 0 1px rgba(74, 226, 141, 0.18);
    }}
    .clue-row.incorrect {{
      border-color: rgba(255, 133, 133, 0.7);
      background: rgba(64, 21, 30, 0.45);
    }}
    .clue-text {{
      color: #dce8ff;
      font-size: 14px;
      line-height: 1.35;
    }}
    .guess {{
      width: 100%;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      padding: 8px 10px;
      background: #07162a;
      border: 1px solid rgba(116, 149, 197, 0.4);
      border-radius: 10px;
      color: #eaf4ff;
      font-family: inherit;
      font-weight: 700;
      outline: none;
      transition: border-color 0.16s ease, box-shadow 0.16s ease;
    }}
    .guess:focus {{
      border-color: var(--focus);
      box-shadow: 0 0 0 3px rgba(98, 176, 255, 0.18);
    }}
    .confetti {{
      position: fixed;
      width: 9px;
      height: 12px;
      top: -20px;
      opacity: 0.95;
      animation: drop 2.5s linear forwards;
      z-index: 9999;
    }}
    @keyframes drop {{
      to {{ transform: translateY(110vh) rotate(680deg); }}
    }}
    @media (max-width: 980px) {{
      .wrap {{ grid-template-columns: 1fr; }}
      .clue-row {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class=\"mesh\"></div>
  <div class=\"wrap\">
    <section class=\"panel\">
      <h2>Crossword Challenge</h2>
      <p class=\"sub\">Type answers in the clue fields. Your letters appear on the board live.</p>
      <div id=\"grid\" class=\"grid\"></div>
    </section>

    <section class=\"panel\">
      <div class=\"clue-header\">
        <h3>Across</h3>
        <span class=\"hint\">Row turns green only when fully correct</span>
      </div>
      <div id=\"across\" class=\"clue-list\"></div>
      <h3>Down</h3>
      <div id=\"down\" class=\"clue-list\"></div>
    </section>
  </div>

  <script>
    const data = {json.dumps(puzzle_data)};
    const answerMap = new Map(data.cells.map(c => [`${{c.x}},${{c.y}}`, c.ch]));
    const numberMap = new Map(data.numbers.map(n => [`${{n.x}},${{n.y}}`, n.n]));
    const cellEls = new Map();
    const charEls = new Map();

    const grid = document.getElementById('grid');
    grid.style.gridTemplateColumns = `repeat(${{data.width}}, 36px)`;

    for (let y = 0; y < data.height; y++) {{
      for (let x = 0; x < data.width; x++) {{
        const key = `${{x}},${{y}}`;
        const cell = document.createElement('div');
        cell.className = 'cell';
        if (answerMap.has(key)) {{
          cell.classList.add('active');
          const num = numberMap.get(key);
          if (num) {{
            const n = document.createElement('span');
            n.className = 'num';
            n.textContent = num;
            cell.appendChild(n);
          }}
          const ch = document.createElement('span');
          ch.className = 'char';
          ch.id = `char-${{x}}-${{y}}`;
          cell.appendChild(ch);
          charEls.set(key, ch);
          cellEls.set(key, cell);
        }}
        grid.appendChild(cell);
      }}
    }}

    const rows = [];
    const acrossDiv = document.getElementById('across');
    const downDiv = document.getElementById('down');

    function clueRow(item, container) {{
      const row = document.createElement('div');
      row.className = 'clue-row';

      const clue = document.createElement('div');
      clue.className = 'clue-text';
      clue.textContent = `${{item.number}}. ${{item.clue}} (${{item.length}})`;

      const input = document.createElement('input');
      input.className = 'guess';
      input.maxLength = item.length;
      input.placeholder = `${{item.length}} letters`;

      row.appendChild(clue);
      row.appendChild(input);
      container.appendChild(row);

      const rowData = {{ item, row, input }};
      rows.push(rowData);
      input.addEventListener('input', () => onGuessInput(rowData));
    }}

    data.across.forEach(item => clueRow({{ ...item, horizontal: true }}, acrossDiv));
    data.down.forEach(item => clueRow({{ ...item, horizontal: false }}, downDiv));

    function onGuessInput(rowData) {{
      const guess = rowData.input.value.toUpperCase().replace(/[^A-Z]/g, '');
      rowData.input.value = guess.slice(0, rowData.item.length);
      applyRowStates();
      applyGridLetters();
      checkFinished();
    }}

    function applyRowStates() {{
      for (const rowData of rows) {{
        const guess = rowData.input.value;
        const full = guess.length === rowData.item.length;
        const correct = full && guess === rowData.item.answer;
        rowData.row.classList.toggle('correct', correct);
        rowData.row.classList.toggle('incorrect', full && !correct);
      }}
    }}

    function applyGridLetters() {{
      const votes = new Map();

      for (const rowData of rows) {{
        const guess = rowData.input.value;
        for (let i = 0; i < guess.length; i++) {{
          const x = rowData.item.horizontal ? rowData.item.x + i : rowData.item.x;
          const y = rowData.item.horizontal ? rowData.item.y : rowData.item.y + i;
          const key = `${{x}},${{y}}`;
          if (!votes.has(key)) votes.set(key, []);
          votes.get(key).push(guess[i]);
        }}
      }}

      for (const [key, charEl] of charEls) {{
        const letters = votes.get(key) || [];
        let letter = '';
        if (letters.length > 0) {{
          const counts = new Map();
          for (const c of letters) counts.set(c, (counts.get(c) || 0) + 1);
          letter = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
        }}
        charEl.textContent = letter;
        charEl.style.opacity = letter ? '1' : '0';
        cellEls.get(key)?.classList.toggle('filled', !!letter);
      }}
    }}

    let confettiDone = false;
    function checkFinished() {{
      const allCorrect = rows.length > 0 && rows.every(r => r.row.classList.contains('correct'));
      if (allCorrect && !confettiDone) {{
        confettiDone = true;
        launchConfetti();
      }}
    }}

    function launchConfetti() {{
      const colors = ['#f94144', '#f8961e', '#43aa8b', '#577590', '#f9c74f', '#57cc99'];
      for (let i = 0; i < 200; i++) {{
        const c = document.createElement('div');
        c.className = 'confetti';
        c.style.left = `${{Math.random() * 100}}vw`;
        c.style.background = colors[Math.floor(Math.random() * colors.length)];
        c.style.animationDelay = `${{Math.random() * 0.7}}s`;
        c.style.transform = `rotate(${{Math.random() * 360}}deg)`;
        document.body.appendChild(c);
        setTimeout(() => c.remove(), 3000);
      }}
    }}
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    payload = request.get_json(silent=True) or {}
    entries = normalize_entries(payload.get("entries", []))

    if len(entries) < 3:
        return jsonify({"error": "Please provide at least 3 valid word/clue pairs."}), 400

    placements = generate_layout(entries)
    if len(placements) < 3:
        return jsonify({"error": "Unable to create a connected puzzle from these words. Try a different set."}), 400

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"crossword_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    blank_path = run_dir / "crossword_blank.png"
    answers_path = run_dir / "crossword_answers.png"
    html_path = run_dir / "crossword_play.html"

    draw_crossword(placements, entries, blank_path, show_answers=False)
    draw_crossword(placements, entries, answers_path, show_answers=True)
    write_playable_html(placements, entries, html_path)

    return jsonify(
        {
            "message": "Crossword generated.",
            "files": {
                "blank_png": f"/outputs/{run_dir.name}/{blank_path.name}",
                "answers_png": f"/outputs/{run_dir.name}/{answers_path.name}",
                "play_html": f"/outputs/{run_dir.name}/{html_path.name}",
            },
            "placed_words": len(placements),
            "requested_words": len(entries),
        }
    )


@app.route("/outputs/<path:filename>")
def outputs(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    port = 5000
    url = f"http://127.0.0.1:{port}"

    if getattr(sys, "frozen", False):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    app.run(debug=not getattr(sys, "frozen", False), port=port)
