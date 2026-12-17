import pytest

from polyact import Pricing, Usage, extract_usage


def test_openai_headline_already_includes_cached_tokens():
    payload = {
        "usage": {
            "prompt_tokens": 10_000,
            "completion_tokens": 500,
            "prompt_tokens_details": {"cached_tokens": 8_000},
            "completion_tokens_details": {"reasoning_tokens": 300},
        }
    }
    usage = extract_usage(payload, "openai")
    # 10_000, not 18_000. Adding the cache column here is a double count.
    assert usage.input_tokens == 10_000
    assert usage.cache_read_tokens == 8_000
    assert usage.uncached_input_tokens == 2_000
    assert usage.reasoning_tokens == 300


def test_anthropic_headline_excludes_both_cache_columns():
    payload = {
        "usage": {
            "input_tokens": 2_000,
            "output_tokens": 500,
            "cache_read_input_tokens": 8_000,
            "cache_creation_input_tokens": 1_000,
        }
    }
    usage = extract_usage(payload, "anthropic")
    # 2_000 + 8_000 + 1_000. Reporting the raw 2_000 understates the bill by 5x.
    assert usage.input_tokens == 11_000
    assert usage.cache_read_tokens == 8_000
    assert usage.cache_write_tokens == 1_000
    assert usage.uncached_input_tokens == 3_000
    # Fresh work and base-rate work are different questions. The 1_000 written
    # to cache were processed fresh, and are billed at the write rate rather
    # than the input rate, so they belong in one figure and not the other.
    assert usage.base_rate_input_tokens == 2_000


def test_a_cache_write_is_billed_once_not_twice():
    # The regression. cost() charged the write tokens at the write rate and
    # then again at the input rate, because the figure it multiplied by the
    # input rate still contained them.
    usage = Usage(
        input_tokens=11_000,
        output_tokens=500,
        cache_read_tokens=8_000,
        cache_write_tokens=1_000,
    )
    pricing = Pricing.per_million(input_=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
    expected = (2_000 * 3.0 + 8_000 * 0.3 + 1_000 * 3.75 + 500 * 15.0) / 1e6
    assert usage.cost(pricing) == pytest.approx(expected)


def test_cache_writes_with_no_write_price_are_not_free():
    # A pricing table that leaves cache_write at zero must not make the tokens
    # vanish: they are still input the provider processed.
    usage = Usage(input_tokens=2_000, cache_write_tokens=1_000)
    assert usage.cost(Pricing.per_million(input_=3.0)) == pytest.approx(0.001 * 3)
    assert usage.uncached_input_tokens == 2_000


def test_the_two_providers_agree_after_normalisation():
    # Same real work, reported in opposite conventions, must produce the same
    # uncached input. This is the test the whole module exists for.
    openai = extract_usage(
        {
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 500,
                "prompt_tokens_details": {"cached_tokens": 8_000},
            }
        },
        "openai",
    )
    anthropic = extract_usage(
        {
            "usage": {
                "input_tokens": 2_000,
                "output_tokens": 500,
                "cache_read_input_tokens": 8_000,
            }
        },
        "anthropic",
    )
    assert openai.input_tokens == anthropic.input_tokens == 10_000
    assert openai.uncached_input_tokens == anthropic.uncached_input_tokens == 2_000


def test_gemini_folds_thoughts_into_output_because_they_bill_as_output():
    payload = {
        "usageMetadata": {
            "promptTokenCount": 5_000,
            "candidatesTokenCount": 400,
            "thoughtsTokenCount": 1_200,
            "cachedContentTokenCount": 3_000,
        }
    }
    usage = extract_usage(payload, "gemini")
    assert usage.output_tokens == 1_600
    assert usage.reasoning_tokens == 1_200
    assert usage.uncached_input_tokens == 2_000


def test_cost_does_not_charge_reasoning_twice():
    usage = Usage(input_tokens=1_000, output_tokens=1_000, reasoning_tokens=800)
    pricing = Pricing.per_million(input_=1.0, output=2.0)
    # 1_000 input at $1/M plus 1_000 output at $2/M. The 800 reasoning tokens
    # are already inside the output total.
    assert usage.cost(pricing) == pytest.approx(0.003)


def test_cache_reads_are_cheaper_than_fresh_input():
    usage = Usage(input_tokens=10_000, cache_read_tokens=9_000, output_tokens=0)
    pricing = Pricing.per_million(input_=3.0, cache_read=0.3)
    # 1_000 fresh at $3/M plus 9_000 cached at $0.30/M
    assert usage.cost(pricing) == pytest.approx(0.001 * 3 + 0.009 * 0.3)


def test_usage_adds_across_turns():
    total = Usage(input_tokens=1, output_tokens=2, calls=1) + Usage(
        input_tokens=3, output_tokens=4, calls=1
    )
    assert (total.input_tokens, total.output_tokens, total.calls) == (4, 6, 2)
    assert total.total_tokens == 10


def test_an_openai_cache_write_is_read_and_billed_at_the_write_rate():
    # The shape OpenRouter documents for a cache-creating turn.
    payload = {"usage": {"prompt_tokens": 1100, "completion_tokens": 50,
                         "prompt_tokens_details": {"cached_tokens": 0,
                                                   "cache_write_tokens": 100}}}
    usage = extract_usage(payload, "openrouter")
    assert usage.cache_write_tokens == 100
    assert usage.input_tokens == 1100
    assert usage.base_rate_input_tokens == 1000
