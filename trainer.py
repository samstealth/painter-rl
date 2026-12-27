"""The trainer: a LoRA on the language half of the painter. One update per batch of attempts (GRPO)."""
import io, os, torch, torch.utils.checkpoint


def pick(head, h, want, temp, size=512):
    """Log-probability of each written token. The vocabulary has about 250,000 words, so a long painting would need many GB at once: do 512 tokens at a time."""
    def part(h, want):
        with torch.autocast(h.device.type, dtype=torch.bfloat16): z = head(h)
        return torch.log_softmax(z.float() / temp, -1).gather(1, want[:, None])[:, 0]
    return torch.cat([torch.utils.checkpoint.checkpoint(part, a, b, use_reentrant=False) for a, b in zip(h.split(size), want.split(size))])


class Trainer:
    def __init__(self, model, lr=5e-5, rank=32, device="cuda:1", clip=0.2):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from peft import LoraConfig, get_peft_model
        self.dev = device; self.clip = clip; self.proc = AutoProcessor.from_pretrained(model)
        m = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map={"": device})
        names = sorted({n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and "language_model" in n and "lm_head" not in n and ".experts." not in n and not n.endswith(".gate")})
        self.m = get_peft_model(m, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=names, bias="none"))
        for p in self.m.parameters():
            if p.requires_grad: p.data = p.data.float()
        self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); self.m.enable_input_require_grads(); self.m.train()
        self.params = [p for p in self.m.parameters() if p.requires_grad]; self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        self.pad = self.proc.tokenizer.convert_tokens_to_ids("<|image_pad|>"); self.targets = len(names)

    def _expand(self, e):
        """Turn each single image marker into as many ids as the picture has patches, and keep mask and logp lined up."""
        from PIL import Image
        if not e["images"]: return e["ids"], e["mask"], e["logp"], {}
        v = self.proc.image_processor(images=[Image.open(io.BytesIO(b)).convert("RGB") for b in e["images"]], return_tensors="pt"); g = v["image_grid_thw"]; per = [int(q.prod()) // self.proc.image_processor.merge_size ** 2 for q in g]
        ids, mask, lp, k = [], [], [], 0
        for i, m, l in zip(e["ids"], e["mask"], e["logp"]):
            if i == self.pad and not m: ids += [i] * per[k]; mask += [0] * per[k]; lp += [0.0] * per[k]; k += 1
            else: ids.append(i); mask.append(m); lp.append(l)
        return ids, mask, lp, dict(pixel_values=v["pixel_values"].to(self.dev, torch.bfloat16), image_grid_thw=g.to(self.dev))

    def logp(self, e):
        ids, mask, old, vis = self._expand(e); ids = torch.tensor([ids], device=self.dev); at = torch.tensor(mask, device=self.dev).nonzero()[:, 0]; old = torch.tensor(old, device=self.dev)[at]
        if vis: vis["mm_token_type_ids"] = (ids == self.pad).long()
        core = self.m.get_base_model()
        with torch.autocast("cuda", dtype=torch.bfloat16): h = core.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **vis).last_hidden_state[0, at - 1]
        return pick(core.lm_head, h, ids[0, at], e.get("temp", 1.0)), old

    def step(self, eps, adv):
        """Raise the tokens of the better attempts, lower those of the worse ones.

        One update per batch, so the weights being updated are the weights that wrote the batch and the ratio should be 1. It is not exactly 1 because
        the painter runs a compressed copy. Clipping that rounding noise pushed the model in a fixed direction whatever the reward said (run see-0
        collapsed), so the ratio is now only reported, never used."""
        use = [(e, a) for e, a in zip(eps, adv) if abs(a) > 1e-6 and sum(e["mask"])]; total = sum(sum(e["mask"]) for e, _ in use); s = dict(drift=0.0, clipped=0.0)
        for e, a in use:
            new, old = self.logp(e); r = torch.exp(new.detach() - old); (-(a * new).sum() / total).backward()
            s["drift"] += float((old - new).detach().sum()) / total; s["clipped"] += float(((r - 1).abs() > self.clip).sum()) / total
        s["grad"] = float(torch.nn.utils.clip_grad_norm_(self.params, 1.0)); self.opt.step(); self.opt.zero_grad(set_to_none=True); return s | dict(tokens=total)

    @torch.no_grad()
    def gap(self, eps):
        """Do trainer and inference engine agree on the probability of the same tokens? They must."""
        d = [(lambda n, o: (n - o).abs())(*self.logp(e)) for e in eps]; d = torch.cat(d); return dict(mean=float(d.mean()), p99=float(d.quantile(0.99)), n=len(d))

    def save(self, path): os.makedirs(path, exist_ok=True); self.m.save_pretrained(path); return path

    def keep(self, path, step):
        """Everything needed to carry on after a machine restart. Written beside the old copy, then swapped in."""
        os.makedirs(path, exist_ok=True); names = [n for n, p in self.m.named_parameters() if p.requires_grad]
        torch.save(dict(step=step, w={n: p.detach().cpu() for n, p in zip(names, self.params)}, opt=self.opt.state_dict()), f"{path}/state.tmp"); os.replace(f"{path}/state.tmp", f"{path}/state.pt")

    def resume(self, path):
        """Returns the next step to run: 0 when there is nothing to resume."""
        if not os.path.exists(f"{path}/state.pt"): return 0
        d = torch.load(f"{path}/state.pt", map_location="cpu", weights_only=True); names = [n for n, p in self.m.named_parameters() if p.requires_grad]; assert set(names) == set(d["w"])
        with torch.no_grad():
            for n, p in zip(names, self.params): p.copy_(d["w"][n])
        self.opt.load_state_dict(d["opt"]); return d["step"]
