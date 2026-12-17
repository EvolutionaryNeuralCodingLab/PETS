"""python -m eye_tracking_system_tools.organize --config <yaml> [--root <animal folder>] [--apply]"""
import argparse
import sys

from .organize_blocks import OrganizeError, apply, load_config, plan, report


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m eye_tracking_system_tools.organize', description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--root', help="the animal's folder (overrides animal_root, e.g. on another computer)")
    ap.add_argument('--apply', action='store_true', help='carry out the moves (default: only show the plan)')
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config, a.root)
        p = plan(cfg)
        report(p, cfg['animal_root'])
        if a.apply:
            apply(p, cfg)
        else:
            print('\ndry run: nothing moved (add --apply to carry out the moves above)')
    except OrganizeError as e:
        print(f'stopped: {e}', file=sys.stderr)
        return 1
    return 0


sys.exit(main())
