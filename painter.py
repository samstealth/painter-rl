"""The painter: a vision-language model that paints in stages. Used for exams and for collecting training attempts.

A whole painting session is ONE token sequence. We keep the exact token ids the model wrote, their log-probabilities, and a mask
that is 1 only on tokens the model wrote. Images appear as a single <|image_pad|> id that both vLLM and the trainer expand the same way.
"""
import base64, io, re, time
import animals as A
import prompts as P


def fence(t):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", t, re.S); return max(m, key=len) if m else None


class Painter:
    def __init__(self, model, lora_rank=32, util=0.42, max_len=12288, guide=True):
        from vllm import LLM
        self.guide = guide
        kw = dict(enable_lora=True, max_lora_rank=lora_rank, max_loras=1) if lora_rank else {}
        self.llm = LLM(model, max_model_len=max_len, gpu_memory_utilization=util, limit_mm_per_prompt={"image": 2}, max_num_seqs=128, logprobs_mode="processed_logprobs", **kw)
        self.tok = self.llm.get_tokenizer(); self.lora = None; self.version = 0
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>"); enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.tail = lambda text, image: enc("\n<|im_start|>user\n" + ("<|vision_start|><|image_pad|><|vision_end|>" if image else "") + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def load(self, path):
        from vllm.lora.request import LoRARequest
        self.version += 1; self.lora = LoRARequest(f"v{self.version}", self.version, path)

    def start(self, subject):
        return self.tok.apply_chat_template([dict(role="system", content=P.SYSTEM), dict(role="user", content=P.FIRST.format(subject=subject) + (P.ANIMAL if self.guide and A.find(subject) else ""))], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)

    def play(self, tasks, paint, temperature=0.85, top_p=1.0, max_tokens=1600, seed=0):
        """tasks: [(subject, mode)] with mode see | blind | swap (sees somebody else's canvas). paint: jobs -> results, order kept."""
        from vllm import SamplingParams
        from PIL import Image
        E = [dict(subject=s, mode=m, ids=list(self.start(s)), mask=[], logp=[], images=[], codes=[], notes=[], errs=[], jpgs=[], cut=0, temp=temperature) for s, m in tasks]
        for e in E: e["mask"] = [0] * len(e["ids"]); e["logp"] = [0.0] * len(e["ids"])
        clock = dict(write=0.0, paint=0.0)
        for stage in range(3):
            t = time.time()
            reqs = [dict(prompt_token_ids=e["ids"], **({"multi_modal_data": {"image": [Image.open(io.BytesIO(b)).convert("RGB") for b in e["images"]]}} if e["images"] else {})) for e in E]
            outs = self.llm.generate(reqs, [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, logprobs=0, seed=seed * 100003 + k * 3 + stage) for k in range(len(E))], use_tqdm=False, lora_request=self.lora)
            clock["write"] += time.time() - t
            for e, o in zip(E, outs):
                x = o.outputs[0]; ids = list(x.token_ids); e["ids"] += ids; e["mask"] += [1] * len(ids); e["logp"] += [d[i].logprob for i, d in zip(ids, x.logprobs)]
                if ids[-1:] != [self.end]: e["ids"].append(self.end); e["mask"].append(0); e["logp"].append(0.0)
                e["cut"] += x.finish_reason == "length"; e["notes"].append(x.text); e["codes"].append(fence(x.text))
            t = time.time()
            for e, (_, jpg, errs, *_r) in zip(E, paint([(str(k), [c or "" for c in e["codes"]]) for k, e in enumerate(E)])):
                e["jpgs"].append(jpg); e["errs"].append(errs[-1] if e["codes"][-1] else "no complete ```python block was found in your reply")
            clock["paint"] += time.time() - t
            if stage == 2: break
            for k, e in enumerate(E):
                txt = dict(subject=e["subject"], stage=P.STAGES[stage + 1], err=f"\nYour last program stopped with an error: {e['errs'][-1]}" if e["errs"][-1] else "")
                see = e["mode"] != "blind"
                if see: e["images"].append(next(E[j % len(E)]["jpgs"][-1] for j in range(k + 1, k + 1 + len(E)) if E[j % len(E)]["subject"] != e["subject"] or j == k + len(E)) if e["mode"] == "swap" else e["jpgs"][-1])
                add = self.tail((P.SEE if see else P.BLIND).format(**txt), see); e["ids"] += add; e["mask"] += [0] * len(add); e["logp"] += [0.0] * len(add)
        return E, {k: round(v, 1) for k, v in clock.items()}
