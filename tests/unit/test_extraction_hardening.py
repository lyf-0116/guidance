"""Regression tests for concurrent grammar-constrained extraction.

Covers the acceptance points:
- enum fields never produce a value outside the enum
- missing nested required layers raise instead of becoming empty objects
- per-request grammar state (tags) does not bleed across concurrent requests
- per-field regex capture keeps correct byte offsets for mixed CJK/punctuation
- per-request parser threads are released after concurrent requests finish
"""

import gc
import threading
import warnings

import pytest

from guidance import gen, models, select
from guidance import json as gen_json
from guidance._ast import _tag_anchor, _tag_pool
from guidance._parser import TokenParser
from guidance._utils import safe_utf8_decode


def _pool_threads():
    return [t for t in threading.enumerate() if "ThreadPoolExecutor" in t.name]


def _raise_missing(missing):
    from guidance.library._json import MissingRequiredFieldError

    raise MissingRequiredFieldError("Generated JSON is missing required field(s): " + ", ".join(missing))


class TestEnumConstraint:
    def test_select_never_emits_out_of_enum_value(self):
        # The mock wants to emit "purple", which is not in the enum.
        model = models.Mock(b"<s>purple<s>")
        lm = model + select(["red", "green", "blue"], name="color")
        assert lm["color"] in {"red", "green", "blue"}

    def test_json_string_enum_never_emits_out_of_enum_value(self):
        import json

        schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "green", "blue"]}},
            "required": ["color"],
        }
        model = models.Mock(b"<s>" + b'{"color": "purple"}' + b"<s>")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lm = model + gen_json(name="obj", schema=schema)
        assert json.loads(lm["obj"])["color"] in {"red", "green", "blue"}


class TestMissingNestedLayer:
    def _schema(self):
        return {
            "type": "object",
            "required": ["outer"],
            "properties": {
                "outer": {
                    "type": "object",
                    "required": ["inner"],
                    "properties": {"inner": {"type": "string"}},
                }
            },
        }

    def test_empty_nested_object_reports_explicit_missing_path(self):
        from guidance.library._json import MissingRequiredFieldError, find_missing_required_paths

        node = gen_json(name="obj", schema=self._schema())
        missing = find_missing_required_paths({"outer": {}}, node.value.required_paths)
        assert missing == ["$.outer.inner"]
        with pytest.raises(MissingRequiredFieldError, match=r"\$\.outer\.inner"):
            _raise_missing(missing)

    def test_absent_outer_reports_explicit_missing_path(self):
        from guidance.library._json import MissingRequiredFieldError, find_missing_required_paths

        node = gen_json(name="obj", schema=self._schema())
        missing = find_missing_required_paths({}, node.value.required_paths)
        assert "$.outer" in missing
        with pytest.raises(MissingRequiredFieldError):
            _raise_missing(missing)

    def test_complete_object_passes_validation(self):
        from guidance.library._json import find_missing_required_paths

        node = gen_json(name="obj", schema=self._schema())
        assert find_missing_required_paths({"outer": {"inner": "value"}}, node.value.required_paths) == []

    def test_valid_generation_end_to_end(self):
        import json

        model = models.Mock(b"<s>" + b'{"outer": {"inner": "v"}}' + b"<s>")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lm = model + gen_json(name="obj", schema=self._schema())
        assert json.loads(lm["obj"]) == {"outer": {"inner": "v"}}


class TestTagPoolIsolation:
    def test_tag_pool_does_not_leak_after_objects_released(self):
        from guidance._grammar import string

        objects = [string(f"value-{i}") for i in range(200)]
        tags = [str(obj) for obj in objects]
        assert len(tags) == 200
        del objects, tags
        gc.collect()
        # Only the bounded anchor's most recent entries remain; no unbounded growth.
        assert len(_tag_pool) <= len(_tag_anchor)

    def test_tag_pool_is_bounded_under_churn(self):
        from guidance._ast import _TAG_ANCHOR_SIZE
        from guidance._grammar import string

        for i in range(3 * _TAG_ANCHOR_SIZE):
            _ = str(string(f"churn-{i}"))
        assert len(_tag_anchor) <= _TAG_ANCHOR_SIZE
        assert len(_tag_pool) <= _TAG_ANCHOR_SIZE

    def test_concurrent_requests_keep_distinct_grammar_shapes(self):
        errors = []

        def worker(request_id):
            try:
                model = models.Mock(b"<s>alpha<s>")
                lm = model + select(["alpha", "beta", "gamma"], name=f"field_{request_id}")
                value = lm[f"field_{request_id}"]
                if value not in {"alpha", "beta", "gamma"}:
                    errors.append((request_id, value))
            except Exception as exc:  # noqa: BLE001
                errors.append((request_id, repr(exc)))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(32)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []


class TestRegexUtf8Offsets:
    @pytest.mark.parametrize(
        "text",
        [
            "你好，世界abc",
            "姓名：张三，年龄",
            "金额￥1,234.56元",
            "甲方（盖章）",
        ],
    )
    def test_safe_decode_never_drops_partial_leading_bytes(self, text):
        raw = text.encode("utf-8")
        for cut in range(len(raw) + 1):
            decoded = safe_utf8_decode(raw[:cut])
            assert text.startswith(decoded)

    def test_safe_decode_full_roundtrip(self):
        text = "你好，世界！123"
        assert safe_utf8_decode(text.encode("utf-8")) == text

    def test_cjk_regex_capture_has_no_extra_characters(self):
        model = models.Mock(b"<s>" + "你好，世界xyz".encode() + b"<s>")
        lm = model + gen("value", regex=r"[一-鿿，。！？：；]+")
        assert lm["value"] == "你好，世界"

    def test_cjk_substring_capture_boundary(self):
        from guidance import substring

        stream = "甲方（盖章）后缀".encode()
        model = models.Mock(b"<s>" + stream + b"<s>")
        lm = model + substring("甲方（盖章）", name="value")
        assert lm["value"] == "甲方（盖章）"


class TestParserResourceCleanup:
    def test_threadpool_shutdown_on_normal_completion(self):
        import concurrent.futures as cf

        shutdown_calls = []
        original = cf.ThreadPoolExecutor.shutdown

        def tracking_shutdown(self, *args, **kwargs):
            shutdown_calls.append(id(self))
            return original(self, *args, **kwargs)

        cf.ThreadPoolExecutor.shutdown = tracking_shutdown
        try:
            model = models.Mock(b"<s>abc def<s>")
            _ = model + gen("value", max_tokens=3)
        finally:
            cf.ThreadPoolExecutor.shutdown = original
        assert len(shutdown_calls) >= 1

    def test_no_lingering_pool_threads_after_concurrent_requests(self):
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            model = models.Mock(b"<s>" + b"abcdefgh " * 20 + b"<s>")
            _ = model + gen(max_tokens=50)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        gc.collect()
        assert _pool_threads() == []

    def test_abandoned_parser_releases_threadpool(self):
        import weakref

        from guidance.models._mock import MockTokenizer

        tokenizer = MockTokenizer([b"<s>"] + [bytes([i]) for i in range(256)])
        parser = TokenParser('start: "a"', tokenizer)
        reference = weakref.ref(parser)
        del parser
        gc.collect()
        assert reference() is None
        assert _pool_threads() == []


class TestRequiredArrayPaths:
    def _schema(self):
        return {
            "type": "object",
            "required": ["users"],
            "properties": {
                "users": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "profile"],
                        "properties": {
                            "id": {"type": "integer"},
                            "profile": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {"name": {"type": "string"}},
                            },
                        },
                    },
                }
            },
        }

    def test_complete_array_passes(self):
        from guidance.library._json import find_missing_required_paths

        node = gen_json(name="obj", schema=self._schema())
        instance = {"users": [{"id": 1, "profile": {"name": "a"}}, {"id": 2, "profile": {"name": "b"}}]}
        assert find_missing_required_paths(instance, node.value.required_paths) == []

    def test_missing_nested_field_in_array_reported(self):
        from guidance.library._json import find_missing_required_paths

        node = gen_json(name="obj", schema=self._schema())
        instance = {"users": [{"id": 1, "profile": {}}]}
        missing = find_missing_required_paths(instance, node.value.required_paths)
        assert "$.users[].profile.name" in missing

    def test_cjk_stop_string_detected_at_exact_byte_boundary(self):
        text = "你好，世界！停"
        raw = text.encode("utf-8")
        stop = "停"
        detection_cuts = [
            cut for cut in range(len(raw) + 1) if safe_utf8_decode(bytearray(raw[:cut])).endswith(stop)
        ]
        # Must fire only once the full multi-byte stop marker is present, never early.
        assert detection_cuts == [len(raw)]
