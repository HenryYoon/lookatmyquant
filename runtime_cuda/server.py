"""CUDA inference behind the shared OpenAI/Anthropic/Responses HTTP transport."""
from contextlib import ExitStack, closing
import os
import threading

from .cli import cuda_open_kwargs
from . import eos_ids, load_drafter, open_model, stream_tokens
from runtime_mlx.server import (
    ClientGone, EFFORTS, OutputParser, Qwen4OutputParser, RequestError, SPECIAL,
    _number, _prepare_vision, _qwen4_effort, apply_repetition_guard, normalize_messages, request_tools,
)


class Engine:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.stack = ExitStack()
        try:
            self.model, self.tokenizer = self.stack.enter_context(open_model(args.model, **cuda_open_kwargs(args)))
            if not 1 <= args.context <= self.model.context_limit:
                raise ValueError(f"CUDA context must be within [1, {self.model.context_limit}]")
            engine = getattr(self.model, "engine", None)
            if engine == "native":
                self.model.warn_native_kv_pressure(args.context)
            self.is_qwen4 = engine == "qwen4"
            self.is_inkling = engine not in ("qwen4", "lamq_torch", "turbo4")
            self.supports_sampling_filters = engine in ("qwen4", "lamq_torch", "inkling_stacked")
            if not self.supports_sampling_filters and (args.top_p != 1 or getattr(args, "top_k", 0)):
                raise ValueError("--top-p and --top-k on CUDA require a Qwen4, stacked Inkling, LAMQ or opgraph model")
            self.supports_prefill_chunk = not self.is_inkling or engine == "inkling_stacked"
            chunk = getattr(args, "prefill_chunk", -1)
            if engine == "inkling_stacked" and chunk is not None and chunk < -1:
                raise ValueError("--prefill-chunk must be -1, 0, or a positive token count")
            if not self.supports_prefill_chunk and chunk not in (-1, None):
                raise ValueError("--prefill-chunk on CUDA requires a Qwen4, Turbo4, stacked Inkling, LAMQ or opgraph model")
            self.ids = {}
            self.eos = eos_ids(self.model, self.tokenizer)
            if self.is_qwen4:
                for special_eos in ("<|im_end|>", "<|endoftext|>"):
                    tid = self.tokenizer.convert_tokens_to_ids(special_eos)
                    unk = getattr(self.tokenizer, "unk_token_id", None)
                    if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                        self.eos.add(tid)
            elif self.is_inkling:
                for key, special in SPECIAL.items():
                    tid = self.tokenizer.convert_tokens_to_ids(special)
                    if not isinstance(tid, int) or tid < 0:
                        raise ValueError(f"tokenizer has no {special}; is this an Inkling-2 model?")
                    self.ids[key] = tid
                self.eos.add(self.ids["eos"])
            self.drafter = getattr(self.model, "drafter", None)
            if not self.is_qwen4 and args.drafter:
                self.drafter = load_drafter(self.model, args.drafter, context=args.context)
            self.draft_block_size = getattr(args, "draft_block_size", None)
            cache_n = int(getattr(args, "prompt_cache", 0) or 0)
            cache_dir = getattr(args, "prompt_cache_dir", None)
            if (cache_n > 0 or cache_dir) and getattr(self.model, "engine", None) in ("triton", "qwen4"):
                from runtime_mlx.prompt_cache_disk import CudaPromptCache

                self.prompt_cache = CudaPromptCache(
                    max_entries=max(1, cache_n or 2),
                    cache_dir=cache_dir,
                    max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
                )
            else:
                self.prompt_cache = None
        except BaseException:
            self.stack.close()
            raise

    def close(self):
        with self.lock:
            self.stack.close()

    def tokenize(self, content, add_special=False):
        return self.tokenizer.encode(content, add_special_tokens=add_special)

    def _repeat_guard_enabled(self) -> bool:
        if getattr(self.args, "no_repeat_guard", False):
            return False
        return os.environ.get("LAMQ_REPEAT_GUARD", "1").strip() not in ("0", "false", "no", "off")

    def _render(self, req, *, generation=False, images=None):
        if images is None and getattr(self, "is_qwen4", False):
            images = []
        messages = normalize_messages(req.get("messages"), images=images)
        if generation and self._repeat_guard_enabled():
            messages, _ = apply_repetition_guard(messages, endpoint=str(req.get("_endpoint", "chat")))
        tools, tool_names = request_tools(req)
        add_generation_prompt = req.get("add_generation_prompt", True)
        if type(add_generation_prompt) is not bool:
            raise RequestError(400, "add_generation_prompt must be a boolean")
        template = req.get("chat_template_kwargs") or {}
        if not isinstance(template, dict):
            raise RequestError(400, "chat_template_kwargs must be an object")
        effort = req.get("reasoning_effort", template.get("reasoning_effort"))
        if isinstance(effort, dict):
            effort = effort.get("effort")
        enable = template.get("enable_thinking")
        if enable is not None and type(enable) is not bool:
            raise RequestError(400, "enable_thinking must be a boolean")
        hard_no_thinking = getattr(self.args, "no_thinking", False) or enable is False
        if hard_no_thinking:
            effort = "none"
        elif effort is None:
            effort = self.args.reasoning_effort
            if enable and effort == "none":
                effort = "low"
        if isinstance(effort, str):
            effort = effort.strip().lower()
            if effort not in EFFORTS:
                raise RequestError(400, "Unknown reasoning effort")
        elif type(effort) not in (float, int) or not 0 <= effort <= 0.99:
            raise RequestError(400, "Reasoning effort must be in [0, 0.99]")
        if getattr(self, "is_qwen4", False):
            effort = _qwen4_effort(effort)
        elif effort == "off":
            effort = "none"
        options = {}
        if not self.is_inkling and not self.is_qwen4:
            options["enable_thinking"] = effort != "none"
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages, tools=tools or None, tokenize=False, reasoning_effort=effort,
                add_generation_prompt=generation or add_generation_prompt, **options,
            )
        except Exception as error:
            raise RequestError(400, f"chat template error: {error}") from error
        return rendered, tool_names, hard_no_thinking, effort

    def render(self, req):
        return self._render(req)[0]

    def prepare(self, req):
        images = [] if getattr(self, "is_qwen4", False) else None
        rendered, tool_names, hard_no_thinking, effort = self._render(req, generation=True, images=images)
        ids = self.tokenize(rendered)
        vision = None
        if images:
            vision = _prepare_vision(self.model.vision, ids, images, self.args.context, req)
            ids = vision.ids
        remaining = self.args.context - len(ids)
        if not ids or remaining < 1:
            raise RequestError(400, "The request exceeds the available context size", "exceed_context_size_error")
        limit = req.get("max_completion_tokens", req.get("max_tokens"))
        if limit is None:
            limit = self.args.max_tokens
        if type(limit) is not int or limit < 1:
            raise RequestError(400, "Completion limit must be a positive integer")
        temperature = req.get("temperature")
        if temperature is None:
            temperature = self.args.temp
        if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
            raise RequestError(400, "Temperature must be in [0, 2]")
        top_p = _number(req, "top_p", self.args.top_p, low=0, high=1)
        top_k = _number(req, "top_k", getattr(self.args, "top_k", 0), low=0, integer=True)
        if not self.supports_sampling_filters and (top_p != 1 or top_k):
            raise RequestError(400, "top_p and top_k on CUDA require a Qwen4, stacked Inkling, LAMQ or opgraph model")
        seed = _number(req, "seed", getattr(self.args, "seed", None), low=-(1 << 63), high=(1 << 64) - 1, integer=True)
        return {
            "ids": ids, "max_tokens": min(limit, remaining), "temperature": temperature, "seed": seed,
            "top_p": top_p, "top_k": top_k,
            "blocked_token": self.ids.get("thinking") if hard_no_thinking else None,
            "starts_in_think": effort != "off" if self.is_qwen4 else rendered.rstrip().endswith("<think>"),
            "tool_names": tool_names,
            "effort": effort,
            "use_cache": vision is None and req.get("cache_prompt", True) is not False,
            "vision": vision,
        }

    def run(self, job, emit, gone):
        if not self.is_inkling:
            parser = Qwen4OutputParser(self.tokenizer, self.eos, job["tool_names"],
                                       starts_in_think=job.get("starts_in_think", self.is_qwen4))
        else:
            parser = OutputParser(self.tokenizer, self.ids, job["tool_names"])
        ids = job["ids"]
        count, finish = 0, "length"
        stats = {}
        stream_kw = dict(
            max_tokens=job["max_tokens"], eos_ids=self.eos,
            blocked_token=job["blocked_token"], drafter=self.drafter,
            draft_block_size=self.draft_block_size, temperature=job["temperature"],
            seed=job["seed"],
            top_p=job.get("top_p", 1.0), top_k=job.get("top_k", 0),
        )
        if self.prompt_cache is not None and job.get("use_cache", True):
            stream_kw["prompt_cache"] = self.prompt_cache
            stream_kw["stats_out"] = stats
        if self.supports_prefill_chunk:
            stream_kw["prefill_chunk"] = getattr(self.args, "prefill_chunk", -1)
            if job.get("vision") is not None:
                stream_kw["prepared_vision"] = job["vision"]
        with self.lock:
            if gone():
                raise ClientGone()
            with closing(stream_tokens(self.model, ids, **stream_kw)) as tokens:
                for count, token in enumerate(tokens, 1):
                    if gone():
                        raise ClientGone()
                    # A model may configure additional end-of-turn tokens.
                    fed = self.ids["eos"] if self.is_inkling and token in self.eos else token
                    for event in parser.feed(fed):
                        emit(*event)
                    if parser.done or count >= job["max_tokens"]:
                        break
            for event in parser.close():
                emit(*event)
            if parser.done:
                finish = parser.finish
        cached = int(stats.get("prompt_cached_tokens", 0) or 0)
        return {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count,
                "prompt_tokens_details": {"cached_tokens": cached}}, finish

    def warmup(self):
        for temperature in (0., 0.7):
            job = self.prepare({"messages": [{"role": "user", "content": "Say OK."}],
                                "max_tokens": 4, "temperature": temperature})
            self.run(job, lambda *_: None, lambda: False)


def main(argv=None):
    from runtime_mlx.server import main as serve_main

    return serve_main(argv, default_device="cuda")


if __name__ == "__main__":
    raise SystemExit(main())
