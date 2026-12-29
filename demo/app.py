import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

ORIG = "Qwen/Qwen3-1.7B"
ORIG_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ADAPT = "nitishpatil18/kannada-qwen3-1.7b"
ADAPT_REV = "e4d8f8a48887d46e9c13ea4081ef3236bc0f5903"

tok_orig = AutoTokenizer.from_pretrained(ORIG, revision=ORIG_REV)
tok_new = AutoTokenizer.from_pretrained(ADAPT, revision=ADAPT_REV)

SAMPLE = "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು ಆಗಿದೆ. ಇದು ದಕ್ಷಿಣ ಭಾರತದ ಪ್ರಮುಖ ತಂತ್ರಜ್ಞಾನ ಕೇಂದ್ರವಾಗಿದೆ."

NOTES = """
### What to know before trusting this model
- Token counts are exact. On held-out Kannada Wikipedia the adapted tokenizer uses about 5.6x fewer tokens than the original.
- Kannada generation quality was **not evaluated**. The model was adapted by training only the new embedding rows, with the rest frozen.
- Sampled Kannada sometimes drifts into another Indic script: 1 of 200 fresh prompts and 4 of 100 earlier prompts in my tests, which used 10 word prompts. Short prompts drift more. The 2 word prompt ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ gave Gujarati script in both a greedy and a sampled try, but I have not measured a rate for short prompts.
- About 4% of continuations (13 of 300) contain broken characters in the middle of the text, and repetition loops happen but were not measured.
- The model only continues text. It often repeats the same sentence and it states false facts: continuing a sentence about Bengaluru, one sample placed the city in America and then looped. Sampling settings here match my tests (temperature 0.6, top-k 20, top-p 0.95, repetition penalty 1.0).
- Model card with all numbers and the test setup: https://huggingface.co/nitishpatil18/kannada-qwen3-1.7b
"""


def count(text):
    if not text or not text.strip():
        return "paste some text"
    a = len(tok_orig(text, add_special_tokens=False)["input_ids"])
    b = len(tok_new(text, add_special_tokens=False)["input_ids"])
    n = len(text)
    lines = [
        f"characters: {n}",
        f"original tokenizer: {a} tokens ({n / max(a, 1):.2f} characters per token)",
        f"adapted tokenizer: {b} tokens ({n / max(b, 1):.2f} characters per token)",
        f"adapted uses {a / max(b, 1):.2f}x fewer tokens",
    ]
    return "\n".join(lines)


_model = None


def get_model():
    global _model
    if _model is None:
        _model = AutoModelForCausalLM.from_pretrained(ADAPT, revision=ADAPT_REV, dtype=torch.float32)
        _model.eval()
    return _model


def generate(prompt, max_new):
    if not prompt or not prompt.strip():
        return "write a Kannada prompt"
    model = get_model()
    ids = tok_new(prompt, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(
            **ids,
            max_new_tokens=int(max_new),
            do_sample=True,
            temperature=0.6,
            top_k=20,
            top_p=0.95,
            repetition_penalty=1.0,
            pad_token_id=tok_new.eos_token_id,
        )
    return tok_new.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


with gr.Blocks(title="KannadaLM Systems Lab demo") as demo:
    gr.Markdown("# KannadaLM Systems Lab demo\nKannada tokenizer adaptation for Qwen3-1.7B: fewer tokens per Kannada text.")
    with gr.Tab("token counter"):
        t_in = gr.Textbox(label="Kannada text", value=SAMPLE, lines=5)
        t_out = gr.Textbox(label="result", lines=5)
        gr.Button("count tokens").click(count, t_in, t_out)
        gr.Markdown("This is one short sample sentence, not typical. The average on held-out Kannada Wikipedia is about 5.6x.")
    with gr.Tab("generate"):
        g_in = gr.Textbox(label="Kannada prompt", value="ಬೆಂಗಳೂರು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ರಾಜಧಾನಿ ಮತ್ತು ಅತಿ ದೊಡ್ಡ ನಗರವಾಗಿದ್ದು ಇದು ದಕ್ಷಿಣ", lines=2)
        g_n = gr.Slider(10, 120, value=40, step=10, label="new tokens (slow on CPU)")
        g_out = gr.Textbox(label="continuation", lines=6)
        gr.Button("generate").click(generate, [g_in, g_n], g_out)
    gr.Markdown(NOTES)

if __name__ == "__main__":
    demo.launch()
