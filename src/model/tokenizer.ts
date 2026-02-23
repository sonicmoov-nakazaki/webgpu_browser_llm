import { decode, encode } from "gpt-tokenizer/encoding/r50k_base"

export const tokenize = (text: string): Uint32Array => {
    return new Uint32Array(encode(text));
}

export const detokenize = (tokens: number[]): string => {
    return decode(tokens);
}