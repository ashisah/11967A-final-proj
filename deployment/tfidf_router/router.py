"""Load the original fitted TF-IDF router and map its intent to an adapter."""
import argparse
import json
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


class Router:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else Path(__file__).resolve().parent
        self.manifest = json.loads((self.directory / "router_manifest.json").read_text())
        for package, expected in self.manifest["packages"].items():
            if version(package) != expected:
                raise RuntimeError(f"{package} must be {expected}; use the separate router environment")
        for name, expected in self.manifest["files_sha256"].items():
            if sha256((self.directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Router artifact checksum mismatch: {name}")
        import joblib
        self.pipeline = joblib.load(self.directory / "model.joblib")
        self.groups = json.loads((self.directory / "intent_to_specialist.json").read_text())
        if set(self.pipeline.classes_) != set(self.groups):
            raise ValueError("Router classes do not match the intent-to-specialist mapping")

    def route(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("A nonempty original customer message is required")
        from threadpoolctl import threadpool_limits
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            probabilities = self.pipeline.predict_proba([message])[0]
        index = int(probabilities.argmax())
        intent = str(self.pipeline.classes_[index])
        return {"predicted_intent": intent, "selected_specialist": self.groups[intent],
                "max_probability": float(probabilities[index]),
                "router_scores": {str(label): float(score) for label, score in zip(self.pipeline.classes_, probabilities)},
                "probability_note": "Not calibrated; no confidence threshold or fallback selected",
                "router_seconds": time.perf_counter() - started}

    def self_check(self):
        from threadpoolctl import threadpool_limits
        rows = [json.loads(line) for line in (self.directory / "validation_check.jsonl").read_text().splitlines()]
        with threadpool_limits(limits=1):
            predictions = self.pipeline.predict([r["instruction"] for r in rows]).tolist()
        if predictions != [r["expected_intent"] for r in rows]:
            raise RuntimeError("Transferred router changed archived validation predictions")
        wrong_intents = sum(p != r["gold_intent"] for p, r in zip(predictions, rows))
        wrong_groups = sum(self.groups[p] != self.groups[r["gold_intent"]] for p, r in zip(predictions, rows))
        return {"status": "passed", "validation_predictions_reproduced": len(rows),
                "wrong_intents": wrong_intents, "wrong_specialists": wrong_groups,
                "router_run_id": self.manifest["router_run_id"], "test_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--message", help="Original customer message, without policy, evidence or gold labels")
    modes.add_argument("--self-check", action="store_true", help="Reproduce all archived validation routes")
    modes.add_argument("--serve", action="store_true", help="JSON-lines stdin/stdout interface for a response runner")
    args = parser.parse_args()
    router = Router()
    if args.self_check:
        print(json.dumps(router.self_check(), indent=2))
    elif args.message is not None:
        print(json.dumps(router.route(args.message), indent=2))
    else:
        import sys
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("A JSON object with an instruction field is required")
                result = {"example_id": request.get("example_id"), **router.route(request["instruction"])}
            except (ValueError, TypeError, KeyError) as exc:
                result = {"error": str(exc)}
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
