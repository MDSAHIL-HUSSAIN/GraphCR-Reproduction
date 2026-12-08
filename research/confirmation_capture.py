"""Observe the frozen functions in memory without editing the scientific sources."""

from __future__ import annotations

import ast
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import gzip
import inspect
import json
from time import perf_counter


@contextmanager
def json_lines(path):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as stream:
        yield lambda row: stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def observe(module, name, observer, before=None, after=None, probabilities=False):
    """Insert only observer expressions at exact statement anchors in audited code."""
    original = getattr(module, name)
    lines, offset = inspect.getsourcelines(original)
    before, after = dict(before or {}), dict(after or {})
    source = ast.parse("".join(lines))

    class Insert(ast.NodeTransformer):
        def visit_Call(self, node):
            if (probabilities and isinstance(node.func, ast.Attribute)
                    and ast.unparse(node.func) == "model.predict_proba"):
                self.probabilities += 1
                return ast.copy_location(ast.Call(
                    func=ast.Attribute(value=ast.Name(id="_confirmation", ctx=ast.Load()),
                                       attr="soft", ctx=ast.Load()),
                    args=[node],
                    keywords=[]), node)
            return self.generic_visit(node)

        probabilities = 0

        def generic_visit(self, node):
            value = super().generic_visit(node)
            if not isinstance(node, ast.stmt):
                return value
            anchor = lines[node.lineno - 1].strip()
            left = before.pop(anchor, None)
            right = after.pop(anchor, None)

            def hook(expression):
                return [ast.copy_location(ast.parse(expression).body[0], node)] if expression else []

            return [*hook(left), value, *hook(right)] if left or right else value

    edit = Insert()
    edit.visit(source)
    if before or after or edit.probabilities != int(probabilities):
        raise RuntimeError(f"Capture anchor mismatch in {name}: {before}, {after}")
    ast.fix_missing_locations(source)
    ast.increment_lineno(source, offset - 1)
    module._confirmation = observer
    exec(compile(source, inspect.getsourcefile(original), "exec"), vars(module))
    return original


class LearningCapture:
    def __init__(self, event, stage, dump_model):
        self.event = event
        self.stage = stage
        self.dump_model = dump_model
        self.capture_seconds = 0.0
        self.times = {}
        self.calls = []
        self.phase = "initial"
        self.component = -1
        self.model_classes = []

    def mark(self, label):
        now = perf_counter()
        if self.times:
            prior = next(reversed(self.times))
            self.times[prior] = now - self.times[prior] - self.capture_seconds
        self.capture_seconds = 0.0
        self.times[label] = now
        self.stage(label)
        # Status I/O takes place outside the phase timer.
        self.times[label] = perf_counter()

    def write(self, row):
        started = perf_counter()
        self.event(row)
        self.capture_seconds += perf_counter() - started

    def raw_graphs(self, entities, graphs):
        started = perf_counter()
        self.event({"kind": "record_order", "records": list(entities)})
        for i, graph in enumerate(graphs):
            self.event({"kind": "input_component", "index": i, "nodes": list(graph),
                        "edges": [(u, v, d["sim"]) for u, v, d in graph.edges(data=True)]})
        self.capture_seconds += perf_counter() - started

    def filtered(self, graph):
        from graphCR.feature_generation.constant import FEATURE_VECTOR

        started = perf_counter()
        self.component += 1
        self.event({"kind": "filtered_component", "index": self.component,
                    "nodes": [(u, vector.tolist() if hasattr(vector, "tolist") else vector)
                              for u, d in graph.nodes(data=True) for vector in (d.get(FEATURE_VECTOR),)],
                    "edges": [(u, v, d[FEATURE_VECTOR].tolist() if hasattr(d[FEATURE_VECTOR], "tolist")
                               else d[FEATURE_VECTOR]) for u, v, d in graph.edges(data=True)]})
        self.capture_seconds += perf_counter() - started

    def hard(self, graph, classified):
        self.write({"kind": "hard_predictions", "component": self.component,
                    "predictions": classified.tolist()})

    def soft(self, predictions):
        self.write({"kind": "probabilities", "component": self.component,
                    "probabilities": predictions.tolist()})
        return predictions

    def trained(self, model, representatives, ids, training, answers):
        started = perf_counter()
        self.dump_model(model)
        self.capture_seconds += perf_counter() - started
        self.model_classes = model.classes_.tolist()
        self.write({"kind": "training", "representative_edge_rows": representatives.tolist(),
                    "rows": [[int(i), *ids[i], int(label)] for i, label in zip(training, answers)],
                    "classes": self.model_classes, "params": model.get_params()})

    @contextmanager
    def install(self, ledger):
        import graphcr_incumbent as incumbent
        from graphCR.active_learning import classification

        saved = []

        def instrument(module, name, **kwargs):
            original = observe(module, name, self, **kwargs)
            saved.append((module, name, original))

        ask = ledger.ask

        @wraps(ask)
        def record_call(u, v):
            cached = tuple(sorted((u, v))) in ledger.answers
            label = ask(u, v)
            self.calls.append((self.phase, u, v, label, cached))
            return label

        ledger.ask = record_call
        try:
            instrument(incumbent, "make_regions", probabilities=True,
                       before={"components = list(observed_components(graphs, clusters, config))":
                               '_confirmation.mark("feature_generation")',
                               "for graph, cluster in components:":
                               '_confirmation.mark("cluster_resolution_and_predictions")',
                               "repaired = classification.handle_cluster_by_edges_with_support(model, cluster, graph)":
                               "_confirmation.filtered(graph)"})
            instrument(incumbent, "train_incumbent",
                       before={"x, _, edge_graph_index, pair_ids = classification.generate_edge_training_data(graphs)":
                               '_confirmation.mark("active_learning")',
                               "while len(set(answers)) < 2 and len(pool) and oracle.remaining:":
                               '_confirmation.phase = "fallback_probe"',
                               "while len(pool) and oracle.remaining and len(training) < oracle.limit:":
                               '_confirmation.phase = "active"',
                               "if min(counts) >= 5:": '_confirmation.mark("classifier_training")',
                               'return model, {"training_rows": len(training), "seed_fallback": fallback_seed,':
                               "_confirmation.trained(model, representatives, ids, training, answers)"})
            instrument(classification, "handle_cluster_by_edges_with_support",
                       after={"classified = model.predict(np.asarray(edge_features))":
                              "_confirmation.hard(graph, classified)"})
            yield
        finally:
            ledger.ask = ask
            for module, name, original in reversed(saved):
                setattr(module, name, original)
            for module in {module for module, _, _ in saved}:
                del module._confirmation


class RefinementCapture:
    def __init__(self, event):
        self.event = event
        self.seconds = 0.0
        self.counts = defaultdict(int)
        self.scored = []

    def write(self, row):
        started = perf_counter()
        self.event(row)
        self.seconds += perf_counter() - started

    def bank(self, region, alternatives, weights, truths):
        self.counts["banks"] += 1
        self.write({"kind": "bank", "region": region.nodes[0], "partitions": alternatives,
                    "weights": [w.tolist() for w in weights], "truth_partition_indices": truths.tolist()})

    def score(self, candidate, gain, lower):
        self.scored.append((candidate, gain.tolist(), lower))

    def decision(self, region, sweep, current, best):
        accepted = best[0] if best is not None else None
        self.counts["evaluated_candidates"] += len(self.scored)
        self.counts["accepted_operations"] += int(best is not None)
        self.write({"kind": "decision", "region": region.nodes[0], "sweep": sweep + 1,
                    "current": current, "accepted": accepted, "scores": self.scored})
        self.scored.clear()

    @contextmanager
    def install(self):
        import partition_refinement as refinement

        original = observe(refinement, "refine", self,
                           after={"truths = np.asarray([rng.choice(len(alternatives), draws, p=w) for w in weights])":
                                  "_confirmation.bank(region, alternatives, weights, truths)",
                                  'lower = float(gain.min() if criterion == "robust" else gain[len(models) // 2])':
                                  "_confirmation.score(candidate, gain, lower)"},
                           before={"if best is not None:":
                                   "_confirmation.decision(region, sweep, current, best)"})
        try:
            yield
        finally:
            refinement.refine = original
            del refinement._confirmation
