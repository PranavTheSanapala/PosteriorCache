"""``softmaxx-gateway --help``: the flags most people need, on one screen.

The gateway has over 80 flags. In one list, the dozen that matter on the first day are
lost among those for one feature each. ``--help-all`` still describes every flag.
"""

from __future__ import annotations

import argparse
import textwrap

WIDTH, COLUMN = 90, 30

COMMON: dict[str, dict[str, str]] = {
    "Model servers": {
        "--upstream": "base URL of your model server, or several with commas between them; "
        "'mock' for a stand-in with made-up answers",
        "--upstream-timeout": "give up on a server that is silent for this many seconds",
        "--hedge-quantile": "with several servers: also ask a second one when a call takes "
        "longer than this share of calls do, e.g. 0.95",
    },
    "Cache": {
        "--ttl": "seconds an answer is kept",
        "--max-entries": "answers kept at most",
        "--cache-snapshot": "keep the cache in this file across restarts",
        "--shared-cache": "Redis address where several gateways share their answers",
        "--cache-scope": "'tenant' keeps each tenant's answers to itself",
        "--semantic-embeddings": "also answer reworded questions, compared by this embedding "
        "server; some get another question's answer",
        "--semantic-embedding-model": "the model's name on that server",
    },
    "Load": {
        "--max-concurrency": "calls the model servers get at once; the rest wait in line",
        "--max-queue": "refuse requests (429) when this many are waiting",
        "--slo-ms": "refuse a request that gets no turn within this many milliseconds",
    },
    "Tenants and money": {
        "--api-keys": "key=tenant, with commas between them; other keys are refused",
        "--tenant-rps": "requests per second for each tenant",
        "--tenant-daily-dollars": "model spend per day for each tenant",
        "--model-prices": "dollars per 1M tokens, e.g. gpt-4o=2.5/10",
    },
    "This process": {
        "--host": "address to listen on; 0.0.0.0 for all",
        "--port": "port to listen on",
        "--config": "TOML file with any of these settings",
        "--profile": "'batch' sets better defaults for a gateway that only runs offline jobs",
    },
}

INTRO = """\
usage: softmaxx-gateway --upstream URL [options]

Put it between your app and your model servers, and give your app
http://localhost:8080/v1 as its base URL. The dashboard is at /dashboard.
"""
OUTRO = "\nEvery other flag: softmaxx-gateway --help-all"


def common_help(parser: argparse.ArgumentParser) -> str:
    flags = {option: action for action in parser._actions for option in action.option_strings}
    lines = [INTRO.rstrip()]
    for section, common in COMMON.items():
        lines += ["", f"{section}:"]
        for option, text in common.items():
            default = flags[option].default
            if default not in (None, 0, "") and option != "--upstream":
                text += f" (default: {default:g})" if isinstance(default, float) else f" (default: {default})"
            lines += _entry(option, text)
    return "\n".join([*lines, OUTRO, ""])


def _entry(option: str, text: str) -> list[str]:
    first, *rest = textwrap.wrap(text, WIDTH - COLUMN)
    return [f"  {option}".ljust(COLUMN) + first, *(" " * COLUMN + row for row in rest)]


class CommonHelp(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print(common_help(parser), end="")
        parser.exit()
