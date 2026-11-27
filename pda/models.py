"""One model interface for every judge, with an on-disk call cache.

Interface
    client.complete(system: str, user: str) -> {"text", "usage", "raw", "latency_s"}
    Attributes: name, provider, model, family, local, params (inference settings).
Providers
    anthropic          official `anthropic` SDK (credentials from the environment
                       or an `ant auth login` profile; never logged).
    openai_compatible  any /v1/chat/completions server (LM Studio, Ollama,
                       vLLM, hosted OpenAI-compatible APIs) via the standard
                       library; key read from the env var named in config.
    scripted           test double that answers from a Python function; it is
                       marked so it can never be mistaken for a real judge.
Determinism
    temperature is sent as 0 where the provider accepts sampling parameters.
    Current Claude models reject them (HTTP 400), so for those the setting is
    recorded as "unsupported" and exact replay comes from the cache, which the
    brief's own guidance relies on ("cache every call").
Cache
    Key = sha256 over provider, model, family, base_url, full system and user
    prompts, inference params, response schema and the pipeline's prompt /
    preprocessing versions.  Any change produces a new key, so stale answers
    are never replayed.  Writes are atomic (temp file + os.replace).  Entries
    keep the raw response, parsed text, usage and validation status.
Failure behaviour
    Network/API errors raise ModelError; the judging layer turns that into an
    invalid judgment (never a score).
"""

import hashlib  # cache keys
import json  # request bodies and cache entries
import os  # environment variables and atomic rename
import tempfile  # atomic cache writes
import time  # latency measurement
import urllib.error  # HTTP errors from the standard library client
import urllib.request  # dependency-free HTTP for OpenAI-compatible servers
from pathlib import Path  # cache directory

CRITERION_DELIMITER = "\n\n=== CRITERION TO SCORE ===\n"  # must equal judging.CRITERION_DELIMITER (asserted in tests)


class ModelError(RuntimeError):
    """A model call failed (network, HTTP status, refusal, malformed reply)."""


class BaseClient:
    """Shared attributes; subclasses implement `_call`."""

    def __init__(self, spec: dict):
        """`spec` is one [[judges]] table from the configuration."""
        self.name = spec["name"]  # unique judge name used in logs
        self.provider = spec["provider"]  # provider kind
        self.model = spec["model"]  # pinned model identifier
        self.family = spec["family"]  # developer/lineage, e.g. "anthropic-claude"
        self.aliases = [a.lower() for a in spec.get("aliases", [])]  # extra labels that mean this family (C2)
        self.local = bool(spec.get("local", False))  # True when it runs on this machine
        self.base_url = spec.get("base_url")  # endpoint for OpenAI-compatible servers
        self.licence = spec.get("licence", "unknown")  # model licence recorded for traceability
        self.params = {"temperature": spec.get("temperature", 0), "max_tokens": spec.get("max_tokens", 1200), "seed": spec.get("seed", 0), "timeout_s": spec.get("timeout_s", 300), "effort": spec.get("effort")}  # explicit inference settings

    def describe(self) -> dict:
        """Judge record for the scorecard (schema needs model, family, local)."""
        return {"model": self.model, "family": self.family, "local": self.local, "name": self.name, "provider": self.provider, "licence": self.licence, "params": self.params}  # extra fields are allowed

    def complete(self, system: str, user: str) -> dict:
        """Call the model once and time it."""
        t0 = time.perf_counter()  # start timer
        out = self._call(system, user)  # provider-specific call
        out["latency_s"] = round(time.perf_counter() - t0, 3)  # wall-clock seconds
        return out  # text, usage, raw, latency

    def _call(self, system: str, user: str) -> dict:  # pragma: no cover - abstract
        """Provider-specific request; must return {"text", "usage", "raw"}."""
        raise NotImplementedError  # subclasses override


class AnthropicClient(BaseClient):
    """Claude models through the official SDK (Messages API)."""

    def __init__(self, spec: dict):
        """Create the SDK client; credentials come from the environment/profile."""
        super().__init__(spec)  # common attributes
        import anthropic  # imported lazily so the core runs without the package

        self._anthropic = anthropic  # keep the module for typed exceptions
        self._client = anthropic.Anthropic(timeout=self.params["timeout_s"], max_retries=2)  # SDK retries 429/5xx itself
        self.params["temperature"] = "unsupported"  # current Claude models reject sampling parameters (400)

    def _call(self, system: str, user: str) -> dict:
        """One Messages request with a JSON-schema output format."""
        head, sep, tail = user.partition(CRITERION_DELIMITER)  # plan block | criterion block
        content = [{"type": "text", "text": head + sep, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": tail}] if sep else user  # cache the plan block, which repeats across criteria
        kwargs = {"model": self.model, "max_tokens": self.params["max_tokens"], "system": system, "messages": [{"role": "user", "content": content}]}  # request
        out_cfg = {"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}  # structured output: guaranteed valid JSON text
        if self.params.get("effort"):  # optional effort level (e.g. "low" for short classification)
            out_cfg["effort"] = self.params["effort"]  # inside output_config, per the API
        kwargs["output_config"] = out_cfg  # attach output settings
        try:  # map SDK errors to ModelError
            resp = self._client.messages.create(**kwargs)  # the call
        except self._anthropic.APIStatusError as exc:  # HTTP error with a status code
            raise ModelError(f"anthropic HTTP {exc.status_code}: {exc.message}") from exc  # no secrets in the message
        except self._anthropic.APIConnectionError as exc:  # network failure
            raise ModelError(f"anthropic connection error: {exc}") from exc  # retryable by the caller
        if resp.stop_reason == "refusal":  # safety decline: not a judgment
            raise ModelError("anthropic refusal")  # invalid judgment, never a score
        text = "".join(b.text for b in resp.content if b.type == "text")  # the JSON answer
        u = resp.usage  # token accounting
        return {"text": text, "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0, "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}, "raw": {"id": resp.id, "stop_reason": resp.stop_reason, "model": resp.model}}  # normalised result


class OpenAICompatClient(BaseClient):
    """Any server implementing POST {base_url}/chat/completions."""

    def _call(self, system: str, user: str) -> dict:
        """One chat completion; JSON mode requested via response_format."""
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": self.params["temperature"], "max_tokens": self.params["max_tokens"], "seed": self.params["seed"], "response_format": {"type": "json_schema", "json_schema": {"name": "judgment", "strict": True, "schema": JUDGE_SCHEMA}}}  # deterministic settings + schema
        headers = {"Content-Type": "application/json"}  # JSON request
        key_env = getattr(self, "_key_env", None)  # name of the env var holding the key
        if key_env and os.environ.get(key_env):  # hosted APIs need a key; local servers do not
            headers["Authorization"] = "Bearer " + os.environ[key_env]  # key never logged or cached
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")  # build request
        try:  # network call
            with urllib.request.urlopen(req, timeout=self.params["timeout_s"]) as r:  # send and wait
                data = json.loads(r.read().decode("utf-8"))  # parse response JSON
        except urllib.error.HTTPError as exc:  # server returned an error status
            raise ModelError(f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc  # short body for diagnosis
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # unreachable / timeout
            raise ModelError(f"connection error: {exc}") from exc  # retryable
        msg = data["choices"][0]["message"]  # first choice
        return {"text": msg.get("content") or "", "usage": data.get("usage", {}), "raw": {"id": data.get("id"), "finish_reason": data["choices"][0].get("finish_reason"), "model": data.get("model")}}  # normalised result

    def __init__(self, spec: dict):
        """Remember which env var holds the key (if any)."""
        super().__init__(spec)  # common attributes
        self._key_env = spec.get("api_key_env")  # e.g. "OPENAI_API_KEY"; None for local servers


class ScriptedClient(BaseClient):
    """Test double: answers come from `fn(system, user) -> str`.  Never a real judge."""

    def __init__(self, spec: dict, fn):
        """`fn` produces the reply text for a prompt."""
        super().__init__({**spec, "provider": "scripted"})  # force the provider label
        self._fn = fn  # reply generator
        self.calls = 0  # number of real (uncached) calls, for cache tests

    def _call(self, system: str, user: str) -> dict:
        """Return the scripted reply."""
        self.calls += 1  # count live calls
        return {"text": self._fn(system, user), "usage": {"input_tokens": len(user) // 4, "output_tokens": 50}, "raw": {"scripted": True}}  # rough token estimate


JUDGE_SCHEMA = {  # the JSON every judge must return (validated again in code)
    "type": "object",  # one object
    "properties": {  # fields
        "criterion_id": {"type": "string"},  # must equal the requested criterion
        "score": {"type": "integer"},  # 0-4, checked in code
        "quote": {"type": "string"},  # verbatim passage, verified in code
        "section_ref": {"type": "string"},  # where the quote is
        "reason": {"type": "string"},  # one evidence-based sentence
        "context_flag": {"type": "boolean"},  # 7.1: hazard forecastable; 9.2: relies on outside help; otherwise ignored
        "auto_fail_found": {"type": "boolean"},  # the criterion's automatic-fail condition is present anywhere, whatever the score
    },
    "required": ["criterion_id", "score", "quote", "section_ref", "reason", "context_flag", "auto_fail_found"],  # all required for strict schemas
    "additionalProperties": False,  # nothing else
}


def make_client(spec: dict):
    """Build a client from one [[judges]] config table (model swap = config only)."""
    kind = spec["provider"]  # which implementation
    if kind == "anthropic":  # Claude via the official SDK
        return AnthropicClient(spec)  # credentials from env/profile
    if kind == "openai_compatible":  # LM Studio, Ollama, vLLM, hosted compatible APIs
        return OpenAICompatClient(spec)  # stdlib HTTP
    raise ValueError(f"unknown provider {kind!r}")  # scripted clients are built in tests only


class CachedClient:
    """Wrap a client so identical calls are replayed from disk.

    `replay_only=True` raises on a cache miss (exact reproduction of a run).
    """

    def __init__(self, client, cache_dir: str, versions: dict, replay_only: bool = False):
        """`versions` holds prompt/preprocessing/rubric versions that enter the key."""
        self.client = client  # wrapped client
        self.dir = Path(cache_dir)  # cache folder
        self.dir.mkdir(parents=True, exist_ok=True)  # create if needed
        self.versions = versions  # e.g. {"prompt": "p3", "rubric_sha256": "..."}
        self.replay_only = replay_only  # forbid live calls when True
        self.stats = {"hits": 0, "misses": 0}  # counters for the run manifest

    def __getattr__(self, item):
        """Expose the wrapped client's attributes (name, family, model ...)."""
        return getattr(self.client, item)  # delegation

    def key(self, system: str, user: str) -> str:
        """sha256 over everything that can change the answer."""
        material = {"provider": self.client.provider, "model": self.client.model, "family": self.client.family, "base_url": self.client.base_url, "params": self.client.params, "schema": JUDGE_SCHEMA, "versions": self.versions, "system": system, "user": user}  # full call identity
        return hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()  # sorted keys -> stable hash

    def complete(self, system: str, user: str) -> dict:
        """Return a cached answer or make (and store) a live call."""
        k = self.key(system, user)  # cache key
        path = self.dir / k[:2] / f"{k}.json"  # two-level layout keeps folders small
        if path.exists():  # cache hit
            self.stats["hits"] += 1  # count
            entry = json.loads(path.read_text(encoding="utf-8"))  # stored entry
            return {**entry["response"], "cached": True, "cache_key": k}  # replay exactly
        if self.replay_only:  # exact replay requested but entry missing
            raise ModelError(f"cache miss in replay-only mode for {self.client.name}")  # never fabricate
        self.stats["misses"] += 1  # count
        resp = self.client.complete(system, user)  # live call (may raise ModelError)
        path.parent.mkdir(parents=True, exist_ok=True)  # ensure sub-folder
        entry = {"key": k, "judge": self.client.describe(), "versions": self.versions, "system": system, "user": user, "response": resp}  # full record for audit
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")  # temp file in the same folder
        with os.fdopen(fd, "w", encoding="utf-8") as f:  # write the entry
            json.dump(entry, f, ensure_ascii=False, indent=1)  # readable JSON
        os.replace(tmp, path)  # atomic publish: readers never see half a file
        return {**resp, "cached": False, "cache_key": k}  # live answer
