export interface GPT2Config {
    vocab_size: number;
    max_seq_len: number;
    embed_dim: number;
    n_heads: number;
    n_layers: number;
    ffn_dim: number;
}

export const GPT2_SMALL: GPT2Config = {
    vocab_size: 50257,
    max_seq_len: 1024,
    embed_dim: 768,
    n_heads: 12,
    n_layers: 12,
    ffn_dim: 3072,
} as const;

export const GPT2_MEDIUM: GPT2Config = {
    vocab_size: 50257,
    max_seq_len: 1024,
    embed_dim: 1024,
    n_heads: 16,
    n_layers: 24,
    ffn_dim: 4096,
} as const;