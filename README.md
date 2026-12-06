# Hamnawa ears v4, Core ML

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-ffcc4d?style=flat)](https://huggingface.co/ahmadawais/hamnawa-ears-urdu-v4-coreml) [![GitHub](https://img.shields.io/badge/GitHub-docs-181717?style=flat&logo=github)](https://github.com/ahmadawais/hamnawa-ears-urdu-v4-coreml) [![License](https://img.shields.io/badge/license-CC_BY--SA_4.0-ef9421?style=flat)](https://creativecommons.org/licenses/by-sa/4.0/) [![Core ML](https://img.shields.io/badge/Core_ML-fp16-0a84ff?style=flat&logo=apple)](https://developer.apple.com/documentation/coreml) [![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-GPU_%2B_Neural_Engine-555555?style=flat&logo=apple)](#speed) [![macOS](https://img.shields.io/badge/macOS-13%2B-555555?style=flat)](#use-it-in-swift) [![Base](https://img.shields.io/badge/base-whisper--large--v3--turbo-412991?style=flat)](https://huggingface.co/Hami23/hamnawa-ears-urdu-v4)

Urdu and English speech to text, on your Mac, at 4× real time. A Core ML conversion of
[Hamnawa ears v4](https://huggingface.co/Hami23/hamnawa-ears-urdu-v4), a Whisper large-v3-turbo fine-tuned for
Pakistani Urdu: Urdu and English in the same sentence, Urdu in Urdu script and English in Latin letters, and
nothing written for coughs and laughs. Nothing leaves the Mac.

The weights live on Hugging Face: **[ahmadawais/hamnawa-ears-urdu-v4-coreml](https://huggingface.co/ahmadawais/hamnawa-ears-urdu-v4-coreml)**. This repo has the docs.

<img src="charts/headline.svg" alt="5.3x fewer errors on mixed Urdu and English, 3.6x fewer on plain Urdu, 4x real time, 612 MB peak memory" width="880">

<img src="charts/accuracy.svg" alt="Word error rate: this conversion 17.3% mixed, 10.8% plain Urdu, 14.8% Pakistani English" width="880">

<img src="charts/speed.svg" alt="Encoder 808 ms per window on the GPU, decoder 16 ms per token on the Neural Engine" width="880">

## Why

Stock Whisper hears mixed Urdu and English as one language or the other: it writes Urdu as broken English, or
translates, or loops. English-only models (Parakeet) can't write Urdu at all. Hamnawa was trained on exactly this
kind of speech. This runs it natively on Apple Silicon with Core ML, with the same accuracy as the original
PyTorch model.

## Accuracy

300 clips from the [UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech) benchmark, short split:
140 mixed Urdu and English, 90 Pakistani-accented English, 70 plain Urdu. Word error rate, lower is better.
Our own run, December 2026.

| | Mixed | Pakistani English | Plain Urdu | Stuck repeating |
|---|---|---|---|---|
| **This Core ML conversion** | **17.3%** | **14.8%** | **10.8%** | 0 |
| Original, PyTorch | 17.2% | 14.9% | 11.0% | 0 |
| Stock whisper-large-v3-turbo, auto language | 91.6% | 16.4% | 39.4% | 3 |
| Parakeet TDT 0.6B (English) | 83.3% | 15.0% | 100% | 0 |

Same accuracy as the original. On English it is as good as an English-only model.

## Speed

MacBook Pro, M1 Max, 64 GB, macOS 27.

| Stage | Compute units | Time |
|---|---|---|
| Encoder | `.cpuAndGPU` | **808 ms** per 30 s window |
| Encoder | `.cpuAndNeuralEngine` | 1925 ms (no faster than the CPU: it doesn't really run on the Neural Engine) |
| Decoder | `.cpuAndNeuralEngine` | **16 ms** per token (GPU 17, CPU 25) |

End to end, pieces of 10 to 15 s cut at pauses: a 44-minute Urdu and English talk took 10.8 minutes,
**about 4× real time**. Peak memory 612 MB, with the weights mapped from disk. Urdu takes more tokens per word
than English, so the decoder is about half the time. First load compiles for your Mac and takes longer; later
loads are quick.

## Files

| File | What | Size |
|---|---|---|
| `AudioEncoder.mlmodelc` | encoder, fp16, `[1, 128, 1, 3000]` log-mel → `[1, 1280, 1, 1500]` | 1.27 GB |
| `TextDecoder.mlmodelc` | decoder with a key/value cache, fp16, one token per call | 344 MB |
| `vocab.json` | the original tokenizer's vocabulary, unchanged | 1 MB |

macOS 13+ or iOS 16+. Download:

```bash
hf download ahmadawais/hamnawa-ears-urdu-v4-coreml --local-dir hamnawa-coreml
```

## Use it in Swift

Three steps: a log-mel spectrogram, the encoder once per 30 s window, then the decoder one token at a time.

**1. Log-mel.** Make it exactly like Hugging Face's `WhisperFeatureExtractor` (Accelerate's vDSP does all of it).
A mel that is even slightly off costs accuracy, so check it.

- 30 s of 16 kHz mono Float, zero padded to 480,000 samples
- 400-point periodic Hann window, hop 160, reflect padding of 200 on both ends
- power spectrum (201 bins), times 128 Slaney mel filters from 0 to 8 kHz
- `log10(max(x, 1e-10))`, drop the last frame (3000 frames)
- clamp to `max - 8`, then `(x + 4) / 4`
- shape `[1, 128, 1, 3000]`, Float16

Check yours against Python once:

```python
from transformers import WhisperFeatureExtractor
mel = WhisperFeatureExtractor(feature_size=128)(audio, sampling_rate=16000, return_tensors="np").input_features
```

**2. Encoder and 3. greedy decoding:**

```swift
import CoreML

let dir = URL(fileURLWithPath: "hamnawa-coreml")
let gpu = MLModelConfiguration(); gpu.computeUnits = .cpuAndGPU
let ane = MLModelConfiguration(); ane.computeUnits = .cpuAndNeuralEngine
let encoder = try MLModel(contentsOf: dir.appendingPathComponent("AudioEncoder.mlmodelc"), configuration: gpu)
let decoder = try MLModel(contentsOf: dir.appendingPathComponent("TextDecoder.mlmodelc"), configuration: ane)

func array(_ shape: [Int], _ type: MLMultiArrayDataType = .float16, fill: Float = 0) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
    for i in 0..<a.count { a[i] = NSNumber(value: fill) }
    return a
}

func transcribe(mel: MLMultiArray) throws -> [Int] {          // mel: [1, 128, 1, 3000] Float16
    let embeds = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
        "melspectrogram_features": mel])).featureValue(for: "encoder_output_embeds")!.multiArrayValue!

    let size = 448, width = 5120
    let keys = try array([1, width, 1, size]), values = try array([1, width, 1, size])
    let update = try array([1, size]), padding = try array([1, size], fill: -10000)
    let prompt = [50258, 50290, 50360, 50364]        // <|startoftranscript|> <|ur|> <|transcribe|> <|notimestamps|>
    let endOfText = 50257
    var token = prompt[0], out: [Int] = []

    for position in 0..<(size - 1) {
        update[position] = 1; if position > 0 { update[position - 1] = 0 }
        padding[position] = 0
        let input = try array([1], .int32, fill: Float(token)), length = try array([1], .int32, fill: Float(position))
        let result = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "input_ids": input, "cache_length": length, "key_cache": keys, "value_cache": values,
            "kv_cache_update_mask": update, "encoder_output_embeds": embeds, "decoder_key_padding_mask": padding]))

        // Write this position's keys and values into the caches.
        let k = result.featureValue(for: "key_cache_updates")!.multiArrayValue!
        let v = result.featureValue(for: "value_cache_updates")!.multiArrayValue!
        for c in 0..<width {
            keys[[0, c, 0, position] as [NSNumber]] = k[c]
            values[[0, c, 0, position] as [NSNumber]] = v[c]
        }

        if position + 1 < prompt.count { token = prompt[position + 1]; continue }   // still feeding the prompt
        let logits = result.featureValue(for: "logits")!.multiArrayValue!
        var best = -1, top = -Float.infinity
        for id in 0...endOfText {                                // never an id above <|endoftext|>
            if out.isEmpty && (id == 220 || id == endOfText) { continue }   // never start with a space or the end
            let x = logits[id].floatValue
            if x > top { top = x; best = id }
        }
        if best == endOfText { break }
        out.append(best); token = best
    }
    return out
}
```

Turn the ids into text with `vocab.json`: invert it (id → token), join the tokens, map each character back to its
byte with GPT-2's byte-to-unicode table, and decode the bytes as UTF-8.

This is the plain version, to read. For speed: write the caches through `dataPointer` instead of subscripts,
reuse the arrays between pieces, and wrap each prediction in `autoreleasepool` (Core ML's IOSurfaces pile up
otherwise in a long run).

**Long audio:** cut it into pieces of 10 to 15 s at pauses and transcribe each.

## Credits

[Hamnawa ears v4](https://huggingface.co/Hami23/hamnawa-ears-urdu-v4) is by **Hammad Ahmad** (Auburn University).
All the credit for the model goes to him; this repo only converts it. Built on OpenAI's
[Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo). Benchmark clips from
[UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech).

## License

The model, like the original: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Give credit to
Hammad Ahmad and share changes under the same license.

## Cite

```bibtex
@misc{ahmad2026hamnawa,
  title        = {Hamnawa ears v4: Whisper large-v3-turbo fine-tuned for Pakistani Urdu and English},
  author       = {Ahmad, Hammad},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Hami23/hamnawa-ears-urdu-v4}}
}

@misc{awais2026hamnawacoreml,
  title        = {Hamnawa ears v4, Core ML},
  author       = {Awais, Ahmad},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/ahmadawais/hamnawa-ears-urdu-v4-coreml}}
}

@misc{radford2022whisper,
  title         = {Robust Speech Recognition via Large-Scale Weak Supervision},
  author        = {Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and McLeavey, Christine and Sutskever, Ilya},
  year          = {2022},
  eprint        = {2212.04356},
  archivePrefix = {arXiv}
}
```
