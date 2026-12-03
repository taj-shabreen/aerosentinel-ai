"""AeroSentinel AI command line.

  python main.py demo         build + ingest + process the sample scenario, run rules, evaluate
  python main.py ask "..."    ask the security assistant a question
  python main.py summary      print the session summary
  python main.py reset        wipe the database, evidence and vector store
  python main.py info         show environment / configuration status
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

warnings.filterwarnings("ignore")


def _service():
    from src.service import AeroSentinelService
    return AeroSentinelService()


def cmd_demo(args) -> int:
    from config import get_settings
    from src.ingestion.scenario_builder import build_demo_scenario
    from src.ingestion.scenario_runner import run_scenario
    from src.utils.evaluation import evaluate
    s = get_settings()
    build_demo_scenario(s)
    svc = _service()
    if args.fresh:
        svc.reset_all()
    res = run_scenario(svc, s.scenarios_dir / "warehouse_demo.json",
                       progress=lambda i, n, f: print(f"  processed {i}/{n}: {f}"))
    print("Ingest:", {r["file"].split("/")[-1]: r["status"] for r in res["ingest"]})
    print("Gemini:", {p.get("gemini_status") for p in res["processed"]})
    print("Alerts:", res["alerts"], "| DB:", svc.repo.counts())
    ev = evaluate(svc.repo, s.scenarios_dir / "warehouse_demo_ground_truth.json")
    print(json.dumps({k: v for k, v in ev.items() if k != "per_frame"}, indent=2))
    return 0


def cmd_ask(args) -> int:
    from src.agent.agent import SecurityAgent
    from src.agent.tools import SecurityTools
    svc = _service()
    ag = SecurityAgent(SecurityTools(svc.repo, svc.memory, svc.settings), svc.settings)
    a = ag.ask(" ".join(args.question))
    print(f"[mode: {a.mode}]\n{a.answer}")
    if a.error:
        print(f"\nNote: {a.error}")
    return 0


def cmd_summary(args) -> int:
    from src.reports.summary import session_summary
    print(json.dumps(session_summary(_service().repo, args.date), indent=2))
    return 0


def cmd_reset(args) -> int:
    _service().reset_all()
    print("All data cleared.")
    return 0


def cmd_info(args) -> int:
    from config import get_settings
    s = get_settings()
    print(f"data_dir={s.data_dir}\ngemini_key_set={s.has_gemini_key}\nvision_model={s.gemini_vision_model}\n"
          f"agent_model={s.gemini_agent_model}\nyolo_weights={s.yolo_weights}\nembedding_backend={s.embedding_backend}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aerosentinel")
    sp = p.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo"); d.add_argument("--fresh", action="store_true", help="clear existing data first"); d.set_defaults(fn=cmd_demo)
    a = sp.add_parser("ask"); a.add_argument("question", nargs="+"); a.set_defaults(fn=cmd_ask)
    s = sp.add_parser("summary"); s.add_argument("--date"); s.set_defaults(fn=cmd_summary)
    sp.add_parser("reset").set_defaults(fn=cmd_reset)
    sp.add_parser("info").set_defaults(fn=cmd_info)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
