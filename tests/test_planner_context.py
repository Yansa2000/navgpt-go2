import copy
import unittest

import httpx

from navgpt.planner.config import RunConfig
from navgpt.planner.runtimes.context import NavigationContext, context_length_error, estimate_tokens


def exchange(i, image=False):
    messages = [
        {"role": "assistant", "content": "I think this is the west side", "tool_calls": [
            {"id": str(i), "function": {"name": "navigate_by_instruction", "arguments": '{"instruction":"continue around building"}'}}]},
        {"role": "tool", "tool_call_id": str(i), "content": "START_ANCHOR" if i == 0 else str(i) + " observed " * 800},
    ]
    if image:
        messages.append({"role": "user", "content": [
            {"type": "text", "text": "front camera"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,TEST"}},
        ]})
    return messages


class ContextTests(unittest.TestCase):
    def test_long_run_bounded_and_valid_pairs(self):
        cfg = RunConfig(context_recent_turns=4, context_memory_chars=5000)
        manager = NavigationContext(cfg)
        messages = [{"role": "system", "content": "Original instruction"}, {"role": "user", "content": "Begin"}]
        prefix = copy.deepcopy(messages)
        count = 0
        for i in range(200):
            messages.extend(exchange(i))
            event = manager.compact(messages, [])
            count += bool(event)
            self.assertEqual(messages[:2], prefix)
            self.assertLess(len(str(messages)), 130000)
            if manager.has_memory:
                self.assertIn("START_ANCHOR", messages[2]["content"])
                self.assertLess(len(messages[2]["content"]), 5700)
            calls = {c["id"] for m in messages for c in m.get("tool_calls", [])}
            results = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
            self.assertEqual(calls, results)
        self.assertGreater(count, 20)

    def test_latest_image_survives_many_text_only_results(self):
        cfg = RunConfig(context_recent_turns=2)
        manager = NavigationContext(cfg)
        messages = [{"role": "system", "content": "Task"}, {"role": "user", "content": "Begin"}]
        messages.extend(exchange(0, image=True))
        for i in range(1, 40):
            messages.extend(exchange(i))
            manager.compact(messages, [])
        images = [b for m in messages if isinstance(m.get("content"), list) for b in m["content"] if b["type"] == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertTrue(any(m.get("tool_call_id") == "0" for m in messages))

    def test_recognize_context_errors_only(self):
        self.assertTrue(context_length_error(httpx.Response(400, text="maximum context length is 65536")))
        self.assertFalse(context_length_error(httpx.Response(400, text="invalid tool schema")))
        self.assertFalse(context_length_error(httpx.Response(429, text="context window")))

    def test_no_removable_history_does_not_retry_same_prompt(self):
        manager = NavigationContext(RunConfig())
        messages = [{"role": "system", "content": "Task"}, {"role": "user", "content": "Begin"}] + exchange(0, image=True)
        original = copy.deepcopy(messages)
        self.assertIsNone(manager.compact(messages, [], force=True, retry=1))
        self.assertEqual(messages, original)

    def test_provider_usage_can_trigger_earlier_compaction(self):
        cfg = RunConfig(context_budget_tokens=10000)
        manager = NavigationContext(cfg)
        messages = [{"role": "system", "content": "Task"}, {"role": "user", "content": "Begin"}]
        for i in range(4):
            messages.extend(exchange(i))
        manager.observe_usage(messages, [], estimate_tokens(messages, []) + 15000)
        event = manager.compact(messages, [])
        self.assertIsNotNone(event)
        self.assertGreater(event["estimated_tokens_before"], cfg.context_budget_tokens)

    def test_emergency_memory_and_history_shrink(self):
        manager = NavigationContext(RunConfig(context_memory_chars=12000))
        messages = [{"role": "system", "content": "Task"}, {"role": "user", "content": "Begin"}]
        for i in range(15):
            messages.extend(exchange(i))
        manager.compact(messages, [])
        lengths = [len(str(messages))]
        for retry in (1, 2):
            event = manager.compact(messages, [], force=True, retry=retry)
            self.assertIsNotNone(event)
            lengths.append(len(str(messages)))
        self.assertGreater(lengths[0], lengths[1])
        self.assertGreater(lengths[1], lengths[2])
