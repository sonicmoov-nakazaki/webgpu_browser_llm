import { GPT2_SMALL, type GPT2Config } from "../model/config";
import { gpt2Forward } from "../model/gpt2";
import type { ModelWeights } from "../model/weights";
import type { Q4ModelWeights } from "../model/weights_q4";
import { destroyGpuKVCache, type GpuKVCache } from "./kv_cache";
import { greedySample, topKSample } from "./sampling";

export interface GenerationOptions {
    maxTokens: number;
    topK?: number;
    temperature?: number;
    useKVCache?: boolean;
    quantized?: boolean;
    config?: GPT2Config;
    onToken?: (token: number, elapsed: number) => void;
}

export const generate = async (
    device: GPUDevice,
    weights: ModelWeights | Q4ModelWeights,
    inputTokens: Uint32Array,
    options: GenerationOptions,
): Promise<number[]> => {
    const tokens = Array.from(inputTokens);
    const useCache = options.useKVCache !== false;
    let cache: GpuKVCache | undefined;
    const config = options.config ?? GPT2_SMALL;
    const { vocab_size } = config;

    for (let i = 0; i < options.maxTokens; i++) {
        console.log(`Generating token ${i + 1}/${options.maxTokens}, current length:${tokens.length}, cache:${useCache}`);
        const t0 = performance.now();

        const result = await gpt2Forward(
            device, new Uint32Array(tokens), weights,
            useCache ? cache : undefined,
            options.quantized,
            config
        );
        if (useCache) {
            cache = result.cache;
        } else {
            destroyGpuKVCache(result.cache);
        }

        const isDecoding = useCache && i > 0;
        const lastLogits = isDecoding
            ? result.logits.slice(0, vocab_size)
            : result.logits.slice(
                (tokens.length - 1) * vocab_size,
                tokens.length * vocab_size
            );

        let nextToken: number;
        if (options.topK) {
            nextToken = topKSample(lastLogits, options.topK, options.temperature ?? 1.0);
        } else {
            nextToken = greedySample(lastLogits);
        }

        tokens.push(nextToken);

        const elapsed = performance.now() - t0;
        options.onToken?.(nextToken, elapsed);
    }

    if (cache) {
        destroyGpuKVCache(cache);
    }

    return tokens;
}
