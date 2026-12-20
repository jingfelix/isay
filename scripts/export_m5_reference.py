"""Export intermediate results of the original PyTorch M5-TTS (CPU, FP32, greedy)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

p = argparse.ArgumentParser()
for n in ("source", "lm", "codec", "wav", "transcript", "text", "out"): p.add_argument("--" + n, required=True)
p.add_argument("--lang", default="Chinese"); p.add_argument("--frames", type=int, default=60)
a = p.parse_args()
sys.path.insert(0, a.source)
torch.set_num_threads(6)
from inference import prepare_prompt
from conditioning import load_conditioning_tokenizer, encode_conditioned_text, load_conditioning_weights
from m5.model.model import CSM, ModelArgs
from m5.codec_qwen12hz import Qwen3TTSTokenizer
from transformers.cache_utils import DynamicCache
from safetensors.torch import load_file

out = Path(a.out); out.mkdir(parents=True, exist_ok=True); shapes = {}
def save(name, value, dtype):
    value = np.ascontiguousarray(value.detach().cpu().numpy() if torch.is_tensor(value) else value).astype(dtype)
    value.tofile(out / name); shapes[name] = list(value.shape)

tok = load_conditioning_tokenizer(str(Path(a.lm) / "tokenizer"))
ids = encode_conditioned_text(tok, a.transcript + a.text, speaker=0, accent=None, lang=a.lang, caption=None)
save("text_ids.i32", np.array(ids), "<i4")
audio = prepare_prompt(a.wav, 24000); save("prompt_audio.f32", audio, "<f4")
codec = Qwen3TTSTokenizer.from_pretrained(a.codec, local_files_only=True)
t = time.time(); codes = codec.encode(audio.numpy(), sr=24000).audio_codes[0]; print("encode", codes.shape, time.time() - t)
save("prompt_codes.i32", codes, "<i4")

args = ModelArgs("llama-30M", "llama-20M", len(tok), 2051, 16, 16, attention_type="sdpa")
model = CSM(args); load_conditioning_weights(model, load_file(Path(a.lm) / "model.safetensors"), tok, allow_vocab_expansion=False)
model = model.eval().float()
text = torch.zeros(len(ids), 17).long(); text[:, -1] = torch.tensor(ids); tm = torch.zeros_like(text).bool(); tm[:, -1] = True
speech = torch.zeros(len(codes), 17).long(); speech[:, :-1] = codes + 1; sm = torch.zeros_like(speech).bool(); sm[:, :-1] = True
tokens, mask = torch.cat([text, speech])[None], torch.cat([tm, sm])[None]
# Record logits of every codebook while decoding greedily.
logits = []
orig_head, n = model.codebook0_head, tokens.shape[1]
model.codebook0_head.register_forward_hook(lambda m, i, o: logits.append(o[0].clone()))
orig_mm = torch.mm
def mm(x, y):
    r = orig_mm(x, y); logits.append(r[0].clone()); return r
torch.mm = mm
with torch.inference_mode():
    cache = DynamicCache(config=model.backbone.config); pos = torch.arange(n)[None]; frames = []
    t = time.time()
    for _ in range(a.frames):
        f = model.generate_frame(tokens, mask, cache, pos, 0.9, 10, need_finish=True, do_sample=False)
        if torch.all(f == 0): print("eos"); break
        frames.append(f[0]); tokens = torch.cat([f, torch.zeros(1, 1).long()], 1)[None]
        mask = torch.cat([torch.ones_like(f).bool(), torch.zeros(1, 1).bool()], 1)[None]; pos = pos[:, -1:] + 1
    print("greedy", len(frames), time.time() - t)
    frames = torch.stack(frames); save("frames.i32", frames, "<i4")
    save("logits.f32", torch.stack(logits)[:16 * len(frames)].view(-1, 16, 2051), "<f4")
    everything = torch.cat([codes, (frames - 1).clamp(0, 2047)])
    save("all_codes.i32", everything, "<i4")
    t = time.time(); wave = codec.decode({"audio_codes": [everything]})[0][0]; print("decode", wave.shape, time.time() - t)
    save("wave.f32", wave, "<f4")
(out / "shapes.json").write_text(json.dumps(shapes, indent=1)); print(shapes)
