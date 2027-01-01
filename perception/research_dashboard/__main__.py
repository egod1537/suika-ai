import argparse
import os
import sys

import uvicorn

from experiment_runtime.paths import ROOT

from .auth import issue_ticket


def main():
    p = argparse.ArgumentParser()
    p.add_argument("operation", nargs="?", choices=["serve", "ticket"], default="serve")
    args = p.parse_args()
    os.umask(0o077)
    if args.operation == "ticket":
        if not (sys.stdout.isatty() or os.getenv("SSH_CONNECTION")):
            raise SystemExit("interactive owner session required")
        print(issue_ticket(ROOT), flush=True)
        return
    from .api import create_app

    uvicorn.run(
        create_app(),
        host="127.0.0.1",
        port=8782,
        workers=1,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws_max_size=4096,
        ws_max_queue=4,
        limit_concurrency=48,
        timeout_keep_alive=7,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
