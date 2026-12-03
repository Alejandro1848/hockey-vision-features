"""Translate options for commands documented before the English CLI migration."""
import sys


def arguments(options, commands=None):
    args = list(sys.argv[1:])
    if args and commands:
        args[0] = commands.get(args[0], args[0])
    for index, arg in enumerate(args):
        if arg.startswith("--"):
            flag, equals, value = arg.partition("=")
            args[index] = options.get(flag, flag) + equals + value
    return args
