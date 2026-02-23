import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

text = "Hello, I am"
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs["input_ids"]
print("tokens:", input_ids[0].tolist())

with torch.no_grad():
    # Embedding
    wte = model.transformer.wte(input_ids)
    wpe = model.transformer.wpe(torch.arange(input_ids.shape[1]).unsqueeze(0))
    hidden = wte + wpe
    print("hidden after embed:", hidden[0, 0, :5].tolist())

    # Layer 0
    block = model.transformer.h[0]

    ln1 = block.ln_1(hidden)
    print("after ln_1:", ln1[0, 0, :5].tolist())

    attn_out = block.attn(ln1)[0]
    print("after attn:", attn_out[0, 0, :5].tolist())

    hidden = hidden + attn_out
    ln2 = block.ln_2(hidden)
    ffn_out = block.mlp(ln2)
    hidden = hidden + ffn_out
    print("after layer 0:", hidden[0, 0, :5].tolist())

    # Full model
    outputs = model(**inputs)
    logits = outputs.logits
    top5 = torch.topk(logits[0, -1], 5)
    print("\nFull model top 5:")
    for val, idx in zip(top5.values, top5.indices):
        token = tokenizer.decode([idx.item()])
        print(f"  {token!r} (id={idx.item()}): {val.item():.4f}")