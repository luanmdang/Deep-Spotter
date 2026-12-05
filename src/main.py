"""python src/main.py <command> .... The README says what each command is for and in which order to run them."""

import argparse
import importlib

# command: (module.function, positional arguments, options). 'name...' takes one or more values, 'option?' is a
# switch, and 'option=param' hands the option to the function under another name.
COMMANDS = {
    'fetch-mmfit': ('data.fetch_mmfit', 'raw_dir', ''),
    'mmfit-windows': ('data.mmfit_windows', 'raw_dir out', ''),
    'train': ('enroll.train', 'protocol watch earbud out seeds', '--wrist-from'),
    'embed': ('enroll.embed', 'run npz', ''),
    'eval-mmfit': ('mmfit.evaluate_run', 'protocol run seeds out', '--folds'),
    'validate': ('mmfit.validate', 'runs...', ''),
    'search': ('mmfit.search', 'out watch_spec earbud_spec', ''),
    'search-report': ('mmfit.search_report', 'out', ''),
    'windows': ('recordings.build', 'marks source out', '--participant'),
    'eval-recordings': ('recordings.evaluate', 'run seeds npz out',
                        '--folds --confident? --workout --query-npz --baselines? --estimated-list?=estimated'),
    'validate-earbud': ('recordings.validate_earbud', 'npz runs...', ''),
    'pairs': ('pairs.run', 'source marks run out', ''),
    'plan': ('report.plan', 'kind', '--runs --data'),
    'numbers': ('report.numbers', '', '--runs --json=json_path'),
    'mmfit-tables': ('report.mmfit_tables', '', '--runs'),
    'spread': ('report.spread', '', '--runs --data'),
    'error-analysis': ('report.error_analysis', '', '--runs'),
}
TYPES = {'seeds': lambda s: [int(v) for v in s.split(',')], 'folds': lambda s: [int(v) for v in s.split(',')], 'draws': int}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python src/main.py', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, (_, args, opts) in COMMANDS.items():
        p = sub.add_parser(name)
        for a in args.split():
            p.add_argument(a.rstrip('.'), nargs='+' if a.endswith('...') else None, type=TYPES.get(a))
        for o in opts.split():
            flag, _, dest = o.partition('=')
            if flag.endswith('?'):
                p.add_argument(flag[:-1], dest=dest or None, action='store_true')
            else:
                p.add_argument(flag, dest=dest or None, type=TYPES.get(flag[2:]))
    ns = vars(parser.parse_args(argv))
    target, args, _ = COMMANDS[ns.pop('command')]
    module, name = target.rsplit('.', 1)
    fn = getattr(importlib.import_module(module), name)
    # Positionals in order, options as keywords (only those given, so the functions' defaults apply).
    pos = [ns.pop(a.rstrip('.')) for a in args.split()]
    fn(*pos, **{k: v for k, v in ns.items() if v not in (None, False)})


if __name__ == '__main__':
    main()
