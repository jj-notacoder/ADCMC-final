"""Entry point: python -m pda ..."""

import sys  # exit with the command's status

from .cli import main  # command dispatcher

sys.exit(main())  # run and exit
