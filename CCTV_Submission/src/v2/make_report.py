from __future__ import annotations

from src.v2.report import make_report


def main() -> None:
    path = make_report()
    print(f"REPORT={path}", flush=True)


if __name__ == "__main__":
    main()
