import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.interface.cli import MIDISeparatorCLI


def main(args=None):
    cli = MIDISeparatorCLI()

    return cli.run(args)


if __name__ == '__main__':
    sys.exit(main())
