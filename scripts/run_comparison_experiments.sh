#!/usr/bin/env bash
# Head-to-head: five pipeline configs x two test sets
#
# Five configurations:
#   1. whisper_only      - Whisper medium CT2 (no LoRA at inference; baseline
#                         ASR text, no punctuation, no LLM)
#   2. sensevoice_zs     - SenseVoice-Small zero-shot (no postprocess)
#   3. sensevoice_rules  - SenseVoice + rule normalizer (recommended lightweight)
#   4. sensevoice_full   - SenseVoice + rules + LLM corrector
#   5. paraformer_full   - Paraformer + punctuation + rules
#
# Two datasets:
#   - valid_industrial (TTS-generated industrial Chinese, 76 samples)
#   - human_samples (real human-recorded official samples, 60 samples)
#
# Per-run artifacts (under $OUT_DIR):
#   <cfg>_<dataset>.yaml         - the resolved config used
#   <cfg>_<dataset>.jsonl        - per-sample predictions
#   <cfg>_<dataset>_summary.json - CER/WER/RTF/keyword-recall aggregates

set -uo pipefail

VALID_MANIFEST="voice_datasets/manifests/valid_industrial.jsonl"
HUMAN_MANIFEST="voice_datasets/manifests/human_samples_manifest.jsonl"
AUDIO_ROOT="."
KEYWORDS="data/terms/industrial_terms.json"

# CPU-only environment — CUDA not available in this sandbox. Force device=cpu
# (or cuda:0 which the backends will transparently fall back to if needed).
DEVICE_OVERRIDE="cpu"
SENSEVOICE_DEVICE="cpu"   # SenseVoice on CPU is the only reliable choice here

OUT_DIR="outputs/comparison_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

LOG="$OUT_DIR/run.log"
echo "out_dir=$OUT_DIR" | tee -a "$LOG"

# Pick the Whisper medium CT2 snapshot that the env actually has.
WHISPER_CT2_PATH="/tmp/asr_models/models--Systran--faster-whisper-medium/snapshots/08e178d48790754d25932bbc082711ddcfdfbc4f"
if [ ! -d "$WHISPER_CT2_PATH" ]; then
    # Fall back to whatever snapshot exists under that cache.
    WHISPER_CT2_PATH="$(ls -d /tmp/asr_models/models--Systran--faster-whisper-medium/snapshots/*/ 2>/dev/null | head -1 | sed 's:/$::')"
fi
if [ -z "$WHISPER_CT2_PATH" ] || [ ! -d "$WHISPER_CT2_PATH" ]; then
    WHISPER_CT2_PATH="/tmp/asr_models/models--Systran--faster-whisper-medium"
fi

run_experiment() {
    local name=$1
    local config=$2
    local manifest=$3
    local audio_root=$4
    local audio_field=${5:-audio}

    local pred="$OUT_DIR/${name}.jsonl"
    local summary="$OUT_DIR/${name}_summary.json"

    echo "" | tee -a "$LOG"
    echo "=== $name ===" | tee -a "$LOG"
    echo "config:   $config" | tee -a "$LOG"
    echo "manifest: $manifest ($audio_field field)" | tee -a "$LOG"

    if ! python3 scripts/transcribe_four_stage.py \
        --manifest "$manifest" \
        --audio-root "$audio_root" \
        --audio-field "$audio_field" \
        --text-field "text" \
        --config "$config" \
        --output "$pred" 2>>"$LOG"; then
        echo "[skip] $name transcribe failed — see $LOG" | tee -a "$LOG"
        return 1
    fi

    if ! python3 scripts/eval_four_stage.py \
        --predictions "$pred" \
        --keyword-dict "$KEYWORDS" \
        --output "$summary" 2>>"$LOG"; then
        echo "[skip] $name eval failed — see $LOG" | tee -a "$LOG"
        return 1
    fi

    echo "[ok] $name -> $summary" | tee -a "$LOG"
}

# Config 1: Whisper-only baseline (no punctuation, no LLM).
cat > "$OUT_DIR/whisper_only.yaml" <<EOF
asr_backend: whisper
enable_punctuation: false
enable_llm: false
whisper:
  model_path: ${WHISPER_CT2_PATH}
  compute_type: float32
  device: ${DEVICE_OVERRIDE}
  beam_size: 5
  vad_filter: true
  initial_prompt: "以下是ABB/贝加莱工业场景高频术语，转写时保持原始大小写和标准写法：ACOPOS D1、ACOPOS P3、ACOPOSmulti、ACOPOStrak、A工位、B工位、C工位、Error -1067186135、ParID、mcTCs坐标系、三环参数、导轨、小贝、小车、报警、编码器、编码器接口、设备温度、点动、自定义机械系统"
EOF

# Config 2: SenseVoice zero-shot (raw ASR text, no postprocess).
cat > "$OUT_DIR/sensevoice_zs.yaml" <<EOF
asr_backend: sensevoice
enable_punctuation: false
enable_llm: false
sensevoice:
  model: iic/SenseVoiceSmall
  device: ${SENSEVOICE_DEVICE}
  use_itn: true
  language: auto
EOF

# Config 3: SenseVoice + rule normalizer (recommended lightweight).
cat > "$OUT_DIR/sensevoice_rules.yaml" <<EOF
asr_backend: sensevoice
enable_punctuation: false
enable_llm: false
sensevoice:
  model: iic/SenseVoiceSmall
  device: ${SENSEVOICE_DEVICE}
  use_itn: true
  language: auto
term_dict_path: configs/industrial_terms.yaml
EOF

# Config 4: SenseVoice + punctuation fallback + rules + LLM.
# Degrades gracefully if punctuation/llama_cpp is missing.
cat > "$OUT_DIR/sensevoice_full.yaml" <<EOF
asr_backend: sensevoice
enable_punctuation: true
enable_llm: true
punctuation:
  model: ct-punc
  device: ${DEVICE_OVERRIDE}
sensevoice:
  model: iic/SenseVoiceSmall
  device: ${SENSEVOICE_DEVICE}
  use_itn: true
  language: auto
llm:
  model_path: models/qwen2.5-1.5b-instruct-q4_k_m.gguf
  n_ctx: 2048
  n_threads: 4
  n_gpu_layers: 0
  max_tokens: 256
term_dict_path: configs/industrial_terms.yaml
EOF

# Config 5: Paraformer + punctuation + rules.
cat > "$OUT_DIR/paraformer_full.yaml" <<EOF
asr_backend: paraformer
enable_punctuation: true
enable_llm: false
punctuation:
  model: ct-punc
  device: ${DEVICE_OVERRIDE}
paraformer:
  model: paraformer-zh
  device: ${DEVICE_OVERRIDE}
term_dict_path: configs/industrial_terms.yaml
EOF

# Iterate configs x datasets. Skip individual runs on failure but keep going.
for manifest_label in "valid:$VALID_MANIFEST:audio" "human:$HUMAN_MANIFEST:audio"; do
    label="${manifest_label%%:*}"
    rest="${manifest_label#*:}"
    manifest="${rest%:*}"
    audio_field="${rest##*:}"

    if [ ! -f "$manifest" ]; then
        echo "[skip] manifest missing: $manifest" | tee -a "$LOG"
        continue
    fi

    for cfg in whisper_only sensevoice_zs sensevoice_rules sensevoice_full paraformer_full; do
        run_experiment "${cfg}_${label}" "$OUT_DIR/${cfg}.yaml" "$manifest" "$AUDIO_ROOT" "$audio_field" || true
    done
done

echo "" | tee -a "$LOG"
echo "All experiments done; results in $OUT_DIR" | tee -a "$LOG"
echo "Wall-clock start: $(date)" | tee -a "$LOG"
