$ErrorActionPreference = "Stop"

python -m pip install -r requirements.txt
python -m pip install pyinstaller==6.16.0

python -m PyInstaller --noconfirm --clean --onefile --name CrosswordApp --add-data "templates;templates" app.py

Write-Host "Build complete: .\\dist\\CrosswordApp.exe"
