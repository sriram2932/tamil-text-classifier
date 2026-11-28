"""Run the classifier as a module: python -m tamil_text_classifier ..."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
