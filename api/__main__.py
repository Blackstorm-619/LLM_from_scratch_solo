"""``python -m api [--host H] [--port P]``: run the API with uvicorn."""

from __future__ import annotations

import argparse
import logging

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LLM-from-scratch API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run("api.main:app", host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
