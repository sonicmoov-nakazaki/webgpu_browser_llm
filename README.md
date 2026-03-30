# WebGPU GPT-2

WebGPU Compute Shader で GPT-2 の推論をフルスクラッチ実装したプロジェクト。
GEMM・Softmax・LayerNorm・Attention など全てのカーネルを WGSL で手書きし、ブラウザ上でテキスト生成を行う。

## 対応モデル

| モデル | パラメータ数 | FP32 | INT4 (Q4) |
|--------|------------|------|-----------|
| GPT-2 Small | 124M | 523MB | 244MB |
| GPT-2 Medium | 345M | 1.45GB | 460MB |

## セットアップ

### 1. 依存パッケージのインストール

```bash
pnpm install
```

### 2. モデルのダウンロード

#### GPT-2 Small (FP32)

```bash
curl -L -o public/models/gpt2/model.safetensors \
  https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

#### GPT-2 Medium (FP32)

```bash
curl -L -o public/models/gpt2-medium/model.safetensors \
  https://huggingface.co/openai-community/gpt2-medium/resolve/main/model.safetensors
```

#### INT4 量子化版の生成

FP32 モデルをダウンロード後、量子化スクリプトで変換する。

```bash
python scripts/quantize.py
```

### 3. 開発サーバーの起動

```bash
pnpm dev
```

ブラウザで表示された URL を開く。WebGPU 対応ブラウザ（Chrome 113+ 推奨）が必要。

## 技術スタック

- **言語**: TypeScript
- **シェーダー**: WGSL (WebGPU Shading Language)
- **ビルド**: Vite
- **トークナイザー**: gpt-tokenizer (r50k_base)
