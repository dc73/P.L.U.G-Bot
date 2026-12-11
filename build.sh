#!/bin/sh
set -e

# Bundle the module into one executable (dist/main) and the archive the
# registry takes (dist/archive.tar.gz). Run ./setup.sh first.
cd `dirname $0`

VENV_NAME="venv"
PYTHON="$VENV_NAME/bin/python"

if ! $PYTHON -m pip install pyinstaller -Uqq; then
    exit 1
fi

$PYTHON -m PyInstaller --onefile --collect-all viam src/main.py

tar -czvf dist/archive.tar.gz meta.json ./dist/main
