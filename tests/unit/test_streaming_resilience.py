import gc
import weakref

import pytest

from guidance import gen, models, string
from guidance._parser import TokenParser
from guidance._utils import Utf8StreamDecoder
from guidance.models._mock import MockTokenizer

UNICODE_TEXT = "客服😊🎉"
UNICODE_BYTES = UNICODE_TEXT.encode("utf-8")
UNICODE_PATTERN = b"<s>" + UNICODE_BYTES + b"<s>"


def _grammar(max_tokens: int = 64, temperature: float = 0.0):
    return gen(max_tokens=max_tokens, temperature=temperature)


def _collect_engine_bytes(lm, grammar):
    chunks = []
    usage = None
    engine_stream = lm.engine(lm._interpreter.state, grammar.ll_grammar())
    while True:
        try:
            chunk = next(engine_stream)
        except StopIteration as stop:
            usage = stop.value
            break
        chunks.append(chunk.new_bytes)
    return chunks, usage


def test_utf8_stream_decoder_reassembles_split_chinese_and_emoji():
    decoder = Utf8StreamDecoder()
    decoded = ""
    for byte in UNICODE_BYTES:
        decoded += decoder.decode(bytes([byte]))
    decoded += decoder.finish()

    assert decoded == UNICODE_TEXT


def test_engine_byte_stream_preserves_unicode_across_token_boundaries():
    lm = models.Mock(byte_patterns=[UNICODE_PATTERN], echo=False)

    chunks, usage = _collect_engine_bytes(lm, _grammar())
    stream_bytes = b"".join(chunks)

    assert stream_bytes == UNICODE_BYTES

    decoder = Utf8StreamDecoder()
    streamed_text = "".join(decoder.decode(chunk) for chunk in chunks)
    streamed_text += decoder.finish()
    assert streamed_text == UNICODE_TEXT
    assert usage.forward_passes > 0


def test_shared_mock_engine_repeated_runs_have_same_byte_output():
    lm = models.Mock(byte_patterns=[UNICODE_PATTERN], echo=False)
    grammar = _grammar()

    first, _ = _collect_engine_bytes(lm, grammar)
    second, _ = _collect_engine_bytes(lm, grammar)

    assert b"".join(first) == UNICODE_BYTES
    assert b"".join(second) == UNICODE_BYTES


def test_chat_completion_streaming_returns_authoritative_unicode_bytes():
    lm = models.Mock(echo=False)
    grammar = string(UNICODE_TEXT).ll_grammar()
    messages = [{"role": "user", "content": "客服机器人"}]

    chunks = list(lm.engine.chat_completion_streaming(messages, grammar))
    streamed_bytes = b"".join(chunk_bytes for chunk_bytes, _captures in chunks)

    assert streamed_bytes == UNICODE_BYTES
    result, _captures = lm.engine.chat_completion(messages, grammar)
    assert result == UNICODE_TEXT


def test_repeated_runs_report_usage_matching_actual_logits_calls():
    runs = []

    for _ in range(3):
        lm = models.Mock(byte_patterns=[UNICODE_PATTERN], echo=False)
        call_token_lengths = []
        original_get_logits = lm.engine.get_logits

        def counting_get_logits(
            token_ids,
            include_all_uncached_tokens=False,
            call_lengths=call_token_lengths,
            get_logits=original_get_logits,
        ):
            call_lengths.append(len(token_ids))
            return get_logits(
                token_ids,
                include_all_uncached_tokens=include_all_uncached_tokens,
            )

        lm.engine.get_logits = counting_get_logits
        result = lm + _grammar()
        runs.append((result, call_token_lengths))

    usages = [result._get_usage() for result, _ in runs]
    for field_name in ("forward_passes", "input_tokens", "cached_input_tokens", "ff_tokens", "output_tokens"):
        assert len({getattr(usage, field_name) for usage in usages}) == 1

    for result, call_token_lengths in runs:
        usage = result._get_usage()
        assert str(result) == UNICODE_TEXT
        assert usage.forward_passes == len(call_token_lengths)
        assert usage.input_tokens == sum(call_token_lengths)


def test_model_stream_final_event_contains_completed_usage():
    lm = models.Mock(byte_patterns=[UNICODE_PATTERN], echo=False)
    stream = lm.stream() + _grammar()

    events = list(stream)
    final_event = events[-1]
    usage = final_event._get_usage()

    assert str(final_event) == UNICODE_TEXT
    assert usage.forward_passes > 0
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0


@pytest.mark.parametrize("insertion_length", [5, 6, 12, 30])
def test_long_chinese_phrase_insertion_is_unique_and_continues(insertion_length):
    before_phrase = "您好，"
    trigger_phrase = "客服"
    insertion_text = "安" * insertion_length
    pattern = b"<s>" + before_phrase.encode("utf-8") + trigger_phrase.encode("utf-8")

    lm = models.Mock(byte_patterns=[pattern], echo=False)
    callback_calls = 0

    def callback(_ctx):
        nonlocal callback_calls
        callback_calls += 1
        if callback_calls == 1:
            return {"injected_text": insertion_text}
        return None

    lm = lm.with_step_config(
        {
            "step_stop_tokens": {trigger_phrase},
            "callback": callback,
        }
    )
    result = lm + gen(max_tokens=220, temperature=0.0)
    text = str(result)
    expected_prefix = before_phrase + insertion_text

    assert callback_calls >= 1
    assert text.startswith(expected_prefix)
    assert text.count(insertion_text) == 1
    assert trigger_phrase not in text[: len(expected_prefix)]


def test_repeated_mock_runs_release_tokenizers_and_parsers():
    model_refs = []

    for _ in range(30):
        lm = models.Mock(echo=False)
        result = lm + gen(max_tokens=8, temperature=0.0)
        model_refs.append(weakref.ref(result))
        del lm, result

    gc.collect()
    gc.collect()

    assert all(model_ref() is None for model_ref in model_refs)
    assert not [obj for obj in gc.get_objects() if isinstance(obj, MockTokenizer)]
    assert not [obj for obj in gc.get_objects() if isinstance(obj, TokenParser)]
