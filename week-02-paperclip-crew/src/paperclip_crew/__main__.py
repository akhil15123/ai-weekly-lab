import argparse
import sys

from .agent import RunContext, run_once
from .client import PaperclipClient
from .llm import llm_from_env
from .roles import ROLES


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "bootstrap":
        from .bootstrap import DEFAULT_MANIFEST, run

        p = argparse.ArgumentParser(prog="paperclip-crew bootstrap")
        p.add_argument("--company-id", required=True)
        p.add_argument("--api-url", default="http://localhost:3100")
        p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p.add_argument("--dry-run", action="store_true")
        return run(p.parse_args(argv[1:]))

    parser = argparse.ArgumentParser(prog="paperclip-crew")
    parser.add_argument("--role", required=True, choices=sorted(ROLES))
    args = parser.parse_args(argv)
    ctx = RunContext.from_env()
    client = PaperclipClient(ctx.api_url, ctx.api_key, ctx.run_id)
    print(run_once(args.role, ctx, client, llm_from_env()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
