"""Command line: ``memory-agent add-user``, ``seed-demo`` and ``serve``."""

from __future__ import annotations

import argparse
import getpass
import secrets
import sys

from learnmem.auth import hash_password
from learnmem.config import Settings
from learnmem.db import Database

# Fictional learners for demonstrations. No real person is described.
DEMO_USERS = ("ana", "ben", "chloe")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memory-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add-user", help="create an account; asks for the password")
    add.add_argument("username")
    commands.add_parser("seed-demo", help="create fictional learners with random passwords")
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("learnmem.api:create_app", factory=True, host=args.host, port=args.port)
        return 0
    settings = Settings()
    db = Database(settings.data_dir / "app.db", settings.session_ttl_s)
    try:
        if args.command == "add-user":
            db.create_user(args.username, hash_password(getpass.getpass("Password: ")))
        else:
            for name in DEMO_USERS:
                password = secrets.token_urlsafe(12)
                db.create_user(name, hash_password(password))
                print(f"{name}  {password}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
