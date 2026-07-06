"""Provider fallback behaviour: rate limits must fail over, not fail the run."""

import pytest

from app.llm.router import (
    AllProvidersFailed,
    LLMError,
    LLMResponse,
    LLMRouter,
    Role,
    parse_json_response,
)


def make_provider(name: str, fail_times: int = 0, retryable: bool = True):
    calls = {"n": 0}

    async def call(model, system, user, json_mode, temperature):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise LLMError(f"{name} simulated 429", retryable=retryable)
        return LLMResponse(text=f"answer from {name}", provider=name, model=model)

    return call, calls


@pytest.fixture
def router(fresh_env, monkeypatch):
    # no real sleeping during backoff
    async def instant_sleep(_):
        pass

    monkeypatch.setattr("app.llm.router.asyncio.sleep", instant_sleep)
    return LLMRouter()


async def test_primary_succeeds(router):
    primary, calls = make_provider("primary")
    fallback, fcalls = make_provider("fallback")
    router.chains[Role.PLANNER] = [(primary, "m1"), (fallback, "m2")]
    resp = await router.complete(Role.PLANNER, "s", "u")
    assert resp.provider == "primary"
    assert fcalls["n"] == 0


async def test_rate_limit_retries_then_falls_back(router):
    primary, calls = make_provider("primary", fail_times=99)  # always 429
    fallback, fcalls = make_provider("fallback")
    router.chains[Role.PLANNER] = [(primary, "m1"), (fallback, "m2")]
    resp = await router.complete(Role.PLANNER, "s", "u")
    assert resp.provider == "fallback"
    assert calls["n"] == 2  # one retry on the primary before giving up
    assert router.usage["fallback"]["calls"] == 1


async def test_retryable_error_recovers_on_retry(router):
    primary, calls = make_provider("primary", fail_times=1)
    router.chains[Role.CRITIC] = [(primary, "m1")]
    resp = await router.complete(Role.CRITIC, "s", "u")
    assert resp.provider == "primary"
    assert calls["n"] == 2


async def test_non_retryable_skips_straight_to_fallback(router):
    primary, calls = make_provider("primary", fail_times=99, retryable=False)
    fallback, _ = make_provider("fallback")
    router.chains[Role.ANALYST] = [(primary, "m1"), (fallback, "m2")]
    resp = await router.complete(Role.ANALYST, "s", "u")
    assert resp.provider == "fallback"
    assert calls["n"] == 1  # no retry on non-retryable errors


async def test_prefer_provider_reorders_chain(router):
    a, a_calls = make_provider("a")
    b, b_calls = make_provider("b")
    a.provider_name, b.provider_name = "a", "b"
    router.chains[Role.VERIFIER] = [(a, "m1"), (b, "m2")]
    resp = await router.complete(Role.VERIFIER, "s", "u", prefer_provider="b")
    assert resp.provider == "b"
    assert a_calls["n"] == 0  # preferred provider tried first, chain otherwise intact
    resp = await router.complete(Role.VERIFIER, "s", "u")
    assert resp.provider == "a"  # no preference -> original order


async def test_all_fail_raises(router):
    a, _ = make_provider("a", fail_times=99)
    b, _ = make_provider("b", fail_times=99)
    router.chains[Role.SYNTHESIZER] = [(a, "m1"), (b, "m2")]
    with pytest.raises(AllProvidersFailed):
        await router.complete(Role.SYNTHESIZER, "s", "u")


def test_parse_json_variants():
    assert parse_json_response('{"a": 1}') == {"a": 1}
    assert parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_response('Here you go:\n{"a": {"b": 2}} hope that helps') == {
        "a": {"b": 2}
    }
    with pytest.raises(Exception):
        parse_json_response("no json here")
