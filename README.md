# Crossword App

Browser-based crossword generator built with Python + Flask.

## Features

- Enter words and clues in a web UI.
- Generates a crossword layout that prioritizes overlap.
- Exports 3 files per run:
  - `crossword_blank.png` (blank grid + clues)
  - `crossword_answers.png` (filled answers + clues)
  - `crossword_play.html` (playable puzzle with guess checking + confetti)

## Run From Source

```bash
python -m pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000`

Generated files are written to `outputs/crossword_YYYYMMDD_HHMMSS/`.

## Build Portable EXE (Windows, One File)

Build command:

```powershell
.\build_exe.ps1
```

Output:

- `dist\CrosswordApp.exe`

How to distribute:

1. Share `dist\CrosswordApp.exe`.
2. Run `CrosswordApp.exe` on another Windows machine.

Notes:

- This is a portable `onefile` build.
- The app automatically opens the browser when started from the exe.
- Generated crossword files are saved next to the exe in `outputs\`.
