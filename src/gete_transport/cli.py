"""Unified entry point for repository workflows."""

import argparse
import sys


def main():
    """Dispatch a subcommand and pass through its arguments."""
    from gete_transport import prepare_case, reproduce_figures, tables
    from gete_transport.benchmark import prepare_box

    commands = {
        "tables": tables.main,
        "figures": reproduce_figures.main,
        "prepare-case": prepare_case.main,
        "prepare-box": prepare_box.main,
    }
    parser = argparse.ArgumentParser(prog="gete-transport", description=__doc__)
    parser.add_argument("command", choices=commands)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv = [f"{parser.prog} {args.command}", *args.arguments]
    commands[args.command]()
