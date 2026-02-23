export const greedySample = (logits: Float32Array): number => {
    let maxIndex = 0;
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
        if (logits[i] > maxVal) {
            maxVal = logits[i];
            maxIndex = i;
        }
    }
    return maxIndex;
}

export const topKSample = (
    logits: Float32Array, k: number, temperature: number = 1.0
): number => {
    const scaled = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
        scaled[i] = logits[i] / temperature;
    }

    const indices = Array.from({ length: logits.length }, (_, i) => i);
    indices.sort((a, b) => scaled[b] - scaled[a]);
    const topK = indices.slice(0, k);

    let maxVal = scaled[topK[0]];
    let sum = 0;
    const probs = new Float32Array(k);
    for (let i = 0; i < k; i++) {
        probs[i] = Math.exp(scaled[topK[i]] - maxVal);
        sum += probs[i];
    }
    for (let i = 0; i < k; i++) {
        probs[i] /= sum;
    }

    let r = Math.random();
    for (let i = 0; i < k; i++) {
        r -= probs[i];
        if (r <= 0) {
            return topK[i];
        }
    }
    return topK[k - 1];
}