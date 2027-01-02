"""Ollama unloading and reranker regressions without live HTTP or workers."""

import inspect
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import semantic_rerank as reranker


def models(*names):
    return {"models": [{"name": name} for name in names]}


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class SlowBody(io.StringIO):
    """Simulate blocking response reads as well as urlopen connection delays."""
    def __init__(self, payload, clock, seconds):
        super().__init__(json.dumps(payload))
        self.clock = clock
        self.seconds = seconds

    def read(self, *args):
        self.clock.now += self.seconds
        return super().read(*args)


class TestSemanticRerank(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.monotonic = self.enterContext(patch.object(
            reranker.time, "monotonic", side_effect=self.clock.monotonic))
        self.sleep = self.enterContext(patch.object(
            reranker.time, "sleep", side_effect=self.clock.sleep))
        self.http = self.enterContext(patch.object(
            reranker, "urlopen", side_effect=AssertionError("live HTTP forbidden")))
        self.worker = self.enterContext(patch.object(
            reranker.subprocess, "run", side_effect=AssertionError("live worker forbidden")))
        self.candidates = [({"passage_id": f"P{i}", "text": text}, score)
                           for i, (text, score) in enumerate([
                               ("ភស្តុតាងទីមួយ។", .8),
                               ("ភស្តុតាងទីពីរ។", .6),
                               ("ភស្តុតាងទីបី។", .4)], 1)]

    def respond(self, *responses):
        responses = list(responses)
        self.http.reset_mock()

        def request(url, *, timeout):
            if not responses:
                raise AssertionError("unexpected HTTP request")
            response = responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            if isinstance(response, io.StringIO):
                return response
            payload, seconds = response if isinstance(response, tuple) else (response, 0)
            self.clock.now += seconds
            return io.StringIO(json.dumps(payload))

        self.http.side_effect = request

    def persistent_models(self, *remaining):
        def request(url, *, timeout):
            payload = models(*remaining) if isinstance(url, str) else {"done": True}
            return io.StringIO(json.dumps(payload))
        self.http.side_effect = request

    def unload_requests(self):
        return [c for c in self.http.call_args_list if not isinstance(c.args[0], str)]

    def status_requests(self):
        return [c for c in self.http.call_args_list if isinstance(c.args[0], str)]

    def test_no_models_initially_loaded_returns_without_unload_or_sleep(self):
        self.respond(models())
        self.assertIsNone(reranker.release_ollama_memory())
        self.http.assert_called_once_with(f"{reranker.OLLAMA_BASE_URL}/api/ps", timeout=30)
        self.sleep.assert_not_called()
        self.monotonic.assert_not_called()

    def test_immediate_successful_unloading(self):
        self.respond(models("qwen2.5:3b"), {"done": True}, models())
        self.assertIsNone(reranker.release_ollama_memory())
        self.assertEqual(len(self.status_requests()), 2)
        self.assertEqual(len(self.unload_requests()), 1)
        self.sleep.assert_not_called()

    def test_delayed_successful_unloading(self):
        self.respond(models("qwen2.5:3b"), {}, models("qwen2.5:3b"),
                     models("qwen2.5:3b"), models())
        self.assertIsNone(reranker.release_ollama_memory())
        self.assertEqual(self.sleep.call_args_list, [call(.5), call(.5)])
        self.assertEqual(self.clock.now, 1)
        self.assertEqual(len(self.unload_requests()), 1)

    def test_multiple_initial_models_unloaded_once_each(self):
        self.respond(models("qwen2.5:3b", "bge-m3"), {}, {}, models("bge-m3"), models())
        self.assertIsNone(reranker.release_ollama_memory())
        requests = self.unload_requests()
        self.assertEqual([json.loads(c.args[0].data)["model"] for c in requests],
                         ["qwen2.5:3b", "bge-m3"])
        self.sleep.assert_called_once_with(.5)

    def test_duplicate_initial_names_do_not_repeat_unload_requests(self):
        self.respond(models("qwen2.5:3b", "qwen2.5:3b", "bge-m3"), {}, {}, models())
        reranker.release_ollama_memory()
        self.assertEqual(len(self.unload_requests()), 2)

    def test_default_interval_budget_and_persistent_models_timeout(self):
        self.assertEqual(reranker._UNLOAD_POLL_INTERVAL, .5)
        self.assertEqual(reranker._UNLOAD_POLL_BUDGET, 30)
        self.persistent_models("qwen2.5:3b", "bge-m3")
        with self.assertRaisesRegex(RuntimeError, "30s polling budget") as caught:
            reranker.release_ollama_memory()
        self.assertIn("qwen2.5:3b", str(caught.exception))
        self.assertIn("bge-m3", str(caught.exception))
        self.assertEqual(self.clock.now, 30)
        self.assertEqual(self.sleep.call_args_list, [call(.5)] * 60)
        self.assertEqual(len(self.status_requests()), 61)  # discovery + 60 polls
        self.assertEqual(len(self.unload_requests()), 2)
        self.assertEqual(self.status_requests()[-1].kwargs["timeout"], .5)

    def test_remaining_names_are_updated_after_each_poll(self):
        self.respond(models("qwen2.5:3b", "bge-m3"), {}, {}, (models("bge-m3"), 30))
        with self.assertRaisesRegex(RuntimeError, "budget: \\['bge-m3'\\]") as caught:
            reranker.release_ollama_memory()
        self.assertNotIn("qwen2.5:3b", str(caught.exception))
        self.sleep.assert_not_called()

    def test_poll_request_timeouts_shrink_with_remaining_budget(self):
        self.respond(models("qwen2.5:3b"), {}, (models("qwen2.5:3b"), 16.75),
                     (models(), .25))
        reranker.release_ollama_memory()
        self.assertEqual([c.kwargs["timeout"] for c in self.status_requests()],
                         [30, 30, 12.75])
        self.assertEqual(self.clock.now, 17.5)
        self.sleep.assert_called_once_with(.5)

    def test_blocking_response_reads_count_toward_deadline(self):
        self.respond(models("qwen2.5:3b"), {},
                     SlowBody(models("qwen2.5:3b"), self.clock, 20),
                     SlowBody(models("qwen2.5:3b"), self.clock, 9.5))
        with self.assertRaises(RuntimeError):
            reranker.release_ollama_memory()
        self.assertEqual([c.kwargs["timeout"] for c in self.status_requests()], [30, 30, 9.5])
        self.assertEqual(self.clock.now, 30)
        self.sleep.assert_called_once_with(.5)

    def test_last_sleep_is_capped_to_remaining_budget(self):
        self.respond(models("qwen2.5:3b"), {}, (models("qwen2.5:3b"), 29.8))
        with self.assertRaises(RuntimeError):
            reranker.release_ollama_memory()
        self.assertAlmostEqual(self.sleep.call_args.args[0], .2)
        self.assertEqual(self.clock.now, 30)
        self.assertEqual(len(self.status_requests()), 2)

    def test_sleep_overshoot_does_not_start_another_status_request(self):
        self.respond(models("qwen2.5:3b"), {}, models("qwen2.5:3b"))
        self.sleep.side_effect = lambda seconds: setattr(self.clock, "now", 31)
        with self.assertRaises(RuntimeError):
            reranker.release_ollama_memory()
        self.assertEqual(len(self.status_requests()), 2)
        self.sleep.assert_called_once_with(.5)

    def test_empty_observation_completed_at_deadline_is_success(self):
        self.respond(models("qwen2.5:3b"), {}, (models(), 30))
        self.assertIsNone(reranker.release_ollama_memory())
        self.sleep.assert_not_called()

    def test_http_overrun_is_not_accepted_as_a_timely_confirmation(self):
        for observed in (models(), models("still-loaded")):
            with self.subTest(observed=observed):
                self.clock.now = 0
                self.respond(models("qwen2.5:3b"), {}, (observed, 30.25))
                with self.assertRaisesRegex(RuntimeError, "exceeded.*polling budget") as caught:
                    reranker.semantic_rerank("សំណួរ", self.candidates)
                self.assertIn("qwen2.5:3b", str(caught.exception))
                self.assertIn("late model list", str(caught.exception))
        self.worker.assert_not_called()

    def test_initial_http_calls_are_outside_polling_budget(self):
        self.respond((models("qwen2.5:3b"), 8), ({}, 40), (models(), 10))
        self.assertIsNone(reranker.release_ollama_memory())
        self.assertEqual(self.clock.now, 58)  # only 10 seconds spent polling
        self.assertEqual([c.kwargs["timeout"] for c in self.http.call_args_list], [30, 60, 30])
        self.sleep.assert_not_called()

    def test_newly_observed_models_prevent_success_without_extra_unload_requests(self):
        self.respond(models("qwen2.5:3b"), {}, (models("another-model"), 30))
        with self.assertRaisesRegex(RuntimeError, "another-model"):
            reranker.release_ollama_memory()
        self.assertEqual(len(self.unload_requests()), 1)
        self.assertEqual(json.loads(self.unload_requests()[0].args[0].data)["model"], "qwen2.5:3b")

    def test_http_and_connection_errors_propagate_at_every_stage(self):
        errors = [HTTPError("http://local", 503, "busy", None, None),
                  URLError("offline"), ConnectionError("connection failed"), TimeoutError("socket timeout")]
        for stage in ("discovery", "unload", "poll"):
            for error in errors:
                with self.subTest(stage=stage, error=type(error).__name__):
                    prefix = [] if stage == "discovery" else [models("qwen2.5:3b")]
                    if stage == "poll":
                        prefix.append({})
                    self.respond(*prefix, error)
                    with self.assertRaises(type(error)) as caught:
                        reranker.semantic_rerank("សំណួរ", self.candidates)
                    self.assertIs(caught.exception, error)
        self.worker.assert_not_called()
        self.sleep.assert_not_called()

    def test_subprocess_never_starts_after_memory_release_timeout(self):
        self.persistent_models("qwen2.5:3b")
        with self.assertRaisesRegex(RuntimeError, "qwen2.5:3b"):
            reranker.semantic_rerank("សំណួរ", self.candidates)
        self.worker.assert_not_called()

    def test_successful_reranking_preserves_worker_payload_scores_and_diagnostics(self):
        self.respond(models("qwen2.5:3b"), {}, models("qwen2.5:3b"), models())
        report = {"scores": [.2, .9, .9], "model": "mock-cross-encoder",
                  "loading_seconds": 1.25, "inference_seconds": .4}

        def worker(*args, **kwargs):
            self.assertEqual(self.clock.now, .5)
            self.assertEqual(self.http.call_count, 4)
            return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")

        self.worker.side_effect = worker
        question = "តើមានភស្តុតាងអ្វី?"
        ranked, diagnostics = reranker.semantic_rerank(question, self.candidates)
        self.assertEqual(ranked, [(self.candidates[1][0], .9), (self.candidates[2][0], .9), (self.candidates[0][0], .2)])
        self.assertIs(ranked[0][0], self.candidates[1][0])
        self.assertEqual(diagnostics, {key: report[key] for key in ("model", "loading_seconds", "inference_seconds")})
        self.worker.assert_called_once_with(
            [sys.executable, "-X", "utf8", str(reranker.WORKER)],
            input=json.dumps({"question": question, "passages": [p["text"] for p, _ in self.candidates]}, ensure_ascii=False),
            capture_output=True, text=True, encoding="utf-8", timeout=300,
        )

    def test_worker_failures_and_invalid_scores_still_reject(self):
        base = {"scores": [.2, .9, .9], "model": "mock", "loading_seconds": 0, "inference_seconds": 0}
        cases = [(1, base, "worker failure", "Semantic reranker failed"),
                 (0, {**base, "scores": [.2]}, "", "Unexpected score count"),
                 (0, {**base, "scores": [.2, float("nan"), .9]}, "", "Invalid reranker scores")]
        for code, report, stderr, expected in cases:
            with self.subTest(expected=expected):
                self.respond(models())
                self.worker.side_effect = None
                self.worker.return_value = SimpleNamespace(returncode=code, stdout=json.dumps(report), stderr=stderr)
                with self.assertRaisesRegex(RuntimeError, expected):
                    reranker.semantic_rerank("សំណួរ", self.candidates)

    def test_public_interfaces_and_http_payloads_remain_compatible(self):
        for name, parameters in (("release_ollama_memory", ()), ("loaded_ollama_models", ()),
                                 ("unload_ollama_model", ("model",)), ("semantic_rerank", ("question", "candidates"))):
            self.assertEqual(tuple(inspect.signature(getattr(reranker, name)).parameters), parameters)
        self.respond(models("qwen2.5:3b", "bge-m3"))
        self.assertEqual(reranker.loaded_ollama_models(), ["qwen2.5:3b", "bge-m3"])
        self.assertEqual(self.http.call_args.kwargs, {"timeout": 30})
        self.respond({"done": True})
        self.assertIsNone(reranker.unload_ollama_model("qwen2.5:3b"))
        request = self.http.call_args.args[0]
        self.assertEqual(request.full_url, f"{reranker.OLLAMA_BASE_URL}/api/generate")
        self.assertEqual(json.loads(request.data), {"model": "qwen2.5:3b", "keep_alive": 0, "stream": False})
        self.assertEqual(self.http.call_args.kwargs, {"timeout": 60})


if __name__ == "__main__":
    unittest.main(verbosity=2)
