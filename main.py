#!/usr/bin/env python3
import sys
import os

# Configura i path di sistema prima dell'import dei moduli
root_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(root_dir, "src")
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from src.main import main

if __name__ == "__main__":
    main()