"""Automatically collect ASR near-homophone corrections for the lexicon.

思路(离线批处理,全部组件项目内已有):
    1. 从 config.yaml 的 terms 词表生成测试短语,中英文别名分组--
       英文命令(start/jog 等)在正式系统 language=zh 下被识别成什么,
       正是要收集的误识别;
    2. 用 Windows SAPI 在独立子进程合成语音:中文短语用中文 voice、
       英文短语用英文 voice,遍历多个语速近似不同说话人;
    3. 程序化混入不同类型、不同信噪比的背景噪声(白噪/粉噪/人声频段
       噪声,或 --noise-dir 提供的真实工厂噪声);
    4. 用 SenseVoice(与正式运行同一后端/模型/配置,包括 language=zh)
       识别;
    5. 识别文本与原始短语不一致 -> 记一条候选误识别对
       (from=识别全文, to=原始短语),并给出字符级差异注释;
    6. 按出现频次统计,输出 asr_homophones 建议片段。

安全设计:
    * 建议**只输出到文件,不自动改写 config.yaml**--误识别对必须人工
      确认后再进配置,避免把偶发/反向的错误纠正写进系统;
    * 建议条目用整句对(识别全文->原始短语),不做字符级自动提炼--
      单字纠正(如"位"->"卫")泛化过度,由人工参考差异注释提炼成
      安全的词级条目(如"复卫: 复位")。

用法(conda 环境):
    conda run -n sjc_asr python scripts/collect_homophones.py
    conda run -n sjc_asr python scripts/collect_homophones.py \
        --rates 120,180,240 --snrs clean,20,10,5 --min-count 2

可选:
    --noise-dir noises/    # 放真实背景噪声 wav(工厂声/人声嘈杂等)
    --voices Huihui,Kangkang
    --limit 30             # 每种组合最多测多少条短语(快速试跑)
    --output docs/homophone_suggestions.yaml
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "industrial_asr" / "voice_operator" / "config.yaml"
SYNTH_SCRIPT = PROJECT_ROOT / "scripts" / "synthesize_tts.py"

TARGET_SR = 16000
# 识别文本里常见的中英文标点与 SenseVoice itag,对齐前去掉。
_ITAG_PATTERN = re.compile(r"<\|[^|]*\|>")
_PUNCT_PATTERN = re.compile(
    r"[-\s，。、！？；：,.!?;:\"'“”‘’()（）\[\]【】<|>《》…]")


# ---------------------------------------------------------------------------
# 测试短语生成
# ---------------------------------------------------------------------------

def build_test_phrases(terms: dict) -> dict[str, list[str]]:
    """从词表构造测试短语,按语言分组返回 {"zh": [...], "en": [...]}。

    含中文字符的短语归 zh(用中文 voice 合成);纯拉丁字母的英文别名
    归 en(用英文 voice 合成)。英文命令在正式系统 language=zh 下会被
    识别成什么(音译/无关中文)正是要收集的误识别。
    """
    groups: dict[str, list[str]] = {"zh": [], "en": []}
    seen = set()
    for cn_key, aliases in (terms or {}).items():
        candidates = [cn_key] + [str(a) for a in (aliases or [])]
        for phrase in candidates:
            phrase = str(phrase).strip()
            if not phrase or phrase in seen:
                continue
            if re.search(r"[一-鿿]", phrase):
                seen.add(phrase)
                groups["zh"].append(phrase)
            elif re.search(r"[A-Za-z]", phrase):
                seen.add(phrase)
                groups["en"].append(phrase)
    return groups


# ---------------------------------------------------------------------------
# 音频工具(numpy 内存级,避免循环调 ffmpeg)
# ---------------------------------------------------------------------------

def resample_linear(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """线性插值重采样到目标采样率;采样率一致时原样返回。"""
    if data.ndim > 1:
        data = data[:, 0]
    if src_sr == dst_sr or data.size == 0:
        return data.astype(np.float32, copy=False)
    duration = data.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_src = np.linspace(0.0, duration, data.size, endpoint=False)
    x_dst = np.linspace(0.0, duration, n_out, endpoint=False)
    resampled = np.interp(x_dst, x_src, data)
    return resampled.astype(np.float32, copy=False)


def make_noise(kind: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """程序化背景噪声:white / pink / babble(人声频段带通+慢包络)。"""
    if kind == "white":
        return rng.standard_normal(n_samples).astype(np.float32)
    if kind == "pink":
        white = rng.standard_normal(n_samples)
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / TARGET_SR)
        freqs[0] = freqs[1] if freqs.size > 1 else 1.0
        spectrum = spectrum / np.sqrt(freqs)
        return np.fft.irfft(spectrum, n_samples).astype(np.float32)
    if kind == "babble":
        # 人声频段(约 300-3400Hz)带通白噪 + 慢随机幅度包络,近似持续人声。
        white = rng.standard_normal(n_samples)
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / TARGET_SR)
        band = (freqs >= 300) & (freqs <= 3400)
        spectrum[~band] = 0
        base = np.fft.irfft(spectrum, n_samples)
        envelope_len = max(2, n_samples // TARGET_SR // 2)
        envelope = np.interp(
            np.linspace(0, 1, n_samples),
            np.linspace(0, 1, envelope_len),
            rng.uniform(0.3, 1.0, envelope_len),
        )
        return (base * envelope).astype(np.float32)
    raise ValueError("unknown noise kind: %s" % kind)


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """按目标信噪比混合语音与噪声,输出裁剪到 [-1, 1]。"""
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if noise.size < speech.size:
        reps = int(np.ceil(speech.size / noise.size))
        noise = np.tile(noise, reps)
    noise = noise[: speech.size]
    speech_rms = float(np.sqrt(np.mean(np.square(speech)))) or 1e-8
    noise_rms = float(np.sqrt(np.mean(np.square(noise))))
    if noise_rms < 1e-8:
        return speech
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    mixed = speech + noise * (target_noise_rms / noise_rms)
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)


# ---------------------------------------------------------------------------
# 文本比对
# ---------------------------------------------------------------------------

def clean_asr_text(text: str) -> str:
    """去掉 itag/标点/空白,统一 NFKC,便于与合成短语比对。"""
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = _ITAG_PATTERN.sub("", value)
    return _PUNCT_PATTERN.sub("", value)


def describe_substitutions(original: str, recognized: str) -> str:
    """给出两个短语的字符级差异标签,如 ``位->卫``;相同返回空串。

    仅供人工参考(定位差异在哪几个字),不作为自动纠正条目--
    单字纠正泛化过度(见模块 docstring 的安全设计)。
    """
    original_clean = clean_asr_text(original)
    recognized_clean = clean_asr_text(recognized)
    if not original_clean or not recognized_clean:
        return ""
    if original_clean == recognized_clean:
        return ""
    matcher = difflib.SequenceMatcher(None, original_clean, recognized_clean,
                                      autojunk=False)
    parts = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        left = original_clean[i1:i2] or "∅"
        right = recognized_clean[j1:j2] or "∅"
        label = {"replace": "%s->%s" % (left, right),
                 "delete": "%s->∅" % left,
                 "insert": "∅->%s" % right}[tag]
        parts.append(label)
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# SAPI 子进程合成与 voice 枚举
# ---------------------------------------------------------------------------

def list_sapi_voices() -> dict[str, list[str]]:
    """在独立子进程里枚举 SAPI voice,按语言分桶(避免 COM 状态污染)。"""
    completed = subprocess.run(
        [sys.executable, str(SYNTH_SCRIPT), "--list-voices"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30.0,
    )
    groups: dict[str, list[str]] = {"zh": [], "en": []}
    for line in (completed.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0] == "VOICE":
            name, languages = parts[1], parts[2]
            blob = (name + languages).lower()
            if "zh" in blob or "chinese" in blob:
                groups["zh"].append(name)
            elif "en" in blob or "english" in blob:
                groups["en"].append(name)
    return groups


def synthesize_isolated(text: str, output_path: Path,
                        voice_name: str | None, rate: int) -> bool:
    """独立子进程合成一条短语(与 TTS 动态播报同一隔离策略)。"""
    command = [sys.executable, str(SYNTH_SCRIPT),
               "--text", text, "--output", str(output_path),
               "--rate", str(rate)]
    if voice_name:
        command += ["--voice-name", voice_name]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30.0,
        )
        return completed.returncode == 0 and output_path.exists()
    except Exception:
        return False


def load_wav_mono(path: Path) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return resample_linear(np.asarray(data), int(sr), TARGET_SR)


# ---------------------------------------------------------------------------
# 建议输出
# ---------------------------------------------------------------------------

def format_suggestions(counter: Counter, samples: dict,
                       existing: set, min_count: int) -> str:
    """把高频误识别对渲染成可直接粘贴进 config.yaml 的建议片段。

    按「正确词 -> 错词列表」分组输出(与 config.yaml 的 asr_homophones
    同构),人工确认后把错词并入对应列表即可。已配置的对不重复建议。
    """
    lines = [
        "# asr_homophones 建议片段(collect_homophones.py 生成)",
        "#",
        "# 用法:逐条确认后,把错词并入 config.yaml 的 asr_homophones 中",
        "# 对应正确词的列表;新正确词则整组粘贴。日常高频词(是啊/哎/",
        "# 好起来这类)不要加,替换会误伤。已配置的对不再重复建议。",
        "",
    ]
    candidates = [
        (recognized, phrase, count)
        for (recognized, phrase), count in counter.items()
        if count >= min_count and recognized != phrase
        and (recognized, phrase) not in existing
    ]
    candidates.sort(key=lambda item: (-item[2], item[1]))
    if not candidates:
        covered = len(existing)
        lines.append("# 没有达到 min_count=%d 的新建议。配置中已有 %d 对。"
                     % (min_count, covered))
        return "\n".join(lines) + "\n"
    grouped: dict[str, list[tuple[str, int]]] = {}
    for recognized, phrase, count in candidates:
        grouped.setdefault(phrase, []).append((recognized, count))
    for phrase in sorted(grouped, key=lambda p: (-sum(
            c for _, c in grouped[p]), p)):
        lines.append("%s:" % phrase)
        for recognized, count in grouped[phrase]:
            sample = samples.get((recognized, phrase)) or []
            note = "%d 次" % count
            if sample:
                note += ";差异: %s;样本: %s" % (sample[0][1], sample[0][0])
            lines.append("  - %s  # %s" % (recognized, note))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="自动收集 SenseVoice 近音词误识别,生成 asr_homophones 建议")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "docs" / "homophone_suggestions.yaml")
    parser.add_argument("--voices", default=None,
                        help="逗号分隔的 SAPI voice 名片段;默认中文短语用"
                             "中文 voice、英文短语用英文 voice")
    parser.add_argument("--rates", default="140,180,230",
                        help="逗号分隔的语速(慢速近似口音/急促)")
    parser.add_argument("--snrs", default="clean,20,10,5",
                        help="逗号分隔的信噪比 dB;clean 表示不加噪")
    parser.add_argument("--english-asr-languages", default="zh,en",
                        help="ASR language hints for English phrases; zh measures production loss, en measures fallback recovery")
    parser.add_argument("--noises", default="white,pink,babble",
                        help="逗号分隔的程序噪声类型")
    parser.add_argument("--noise-dir", type=Path, default=None,
                        help="真实背景噪声 wav 目录(可选,与程序噪声叠加使用)")
    parser.add_argument("--min-count", type=int, default=2,
                        help="误识别对至少出现多少次才进建议")
    parser.add_argument("--limit", type=int, default=0,
                        help="每种 voice/rate 组合最多测试多少条短语(0=全部)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    import yaml

    from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend
    from industrial_asr.voice_operator import voice_loop

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    voice_loop.load_lexicon(str(args.config))
    terms = config.get("terms", {}) or {}
    phrase_groups = build_test_phrases(terms)
    # Chinese aliases are test inputs, but the correction target must always
    # be the canonical config key (e.g. ??/?? -> ??), never another
    # alias. English phrases remain their own canonical alias target.
    canonical_target: dict[str, str] = {}
    for canonical, aliases in terms.items():
        for phrase in [canonical] + [str(x) for x in (aliases or [])]:
            phrase = phrase.strip()
            if phrase:
                canonical_target[phrase] = (
                    str(canonical) if re.search(r"[?-?]", str(canonical))
                    else phrase
                )
    # asr_homophones 为「正确词 -> 错词列表」分组格式,展开成对集合。
    existing = set()
    for target, sources in (config.get("asr_homophones", {}) or {}).items():
        source_list = (sources if isinstance(sources, (list, tuple))
                       else [sources])
        for source in source_list:
            existing.add((str(source).strip(), str(target).strip()))

    # 每种语言的可用 voice:显式指定的优先,否则取该语言的 SAPI voice
    # (中文短语用中文 voice,英文短语用英文 voice,避免中文 voice 念英文)。
    voice_groups = list_sapi_voices()
    chosen = ([v.strip() for v in args.voices.split(",") if v.strip()]
              if args.voices else None)
    voices_for = {
        lang: chosen if chosen else (voice_groups.get(lang) or [])
        for lang in ("zh", "en")
    }
    rates = [int(r) for r in args.rates.split(",") if r.strip()]
    snrs = []
    for token in args.snrs.split(","):
        token = token.strip().lower()
        if token == "clean":
            snrs.append(None)
        elif token:
            snrs.append(float(token))
    noise_kinds = [n.strip() for n in args.noises.split(",") if n.strip()]
    file_noises = []
    if args.noise_dir and args.noise_dir.is_dir():
        file_noises = sorted(p for p in args.noise_dir.glob("*.wav"))

    # (语言, 短语) 展平;limit 按语言各自截断,避免一种语言挤掉另一种。
    items: list[tuple[str, str]] = []
    for lang in ("zh", "en"):
        phrases = phrase_groups.get(lang) or []
        if args.limit > 0:
            phrases = phrases[: args.limit]
        items += [(lang, phrase) for phrase in phrases]

    if not any(voices_for.values()):
        print("[collect] 未找到可用的 SAPI voice,无法合成。")
        return 1
    if not items:
        print("[collect] 词表里没有可测试短语。")
        return 1

    asr_conf = config.get("asr", {}) or {}
    english_asr_languages = [x.strip() for x in args.english_asr_languages.split(",") if x.strip()]
    if not english_asr_languages:
        english_asr_languages = [str(asr_conf.get("language", "zh"))]
    backend = SenseVoiceBackend(
        model=asr_conf.get("model", "iic/SenseVoiceSmall"),
        device=asr_conf.get("device", "cuda:0"),
        use_itn=bool(asr_conf.get("use_itn", True)),
        language=asr_conf.get("language", "zh"),
        checkpoint=asr_conf.get("checkpoint"),
        ncpu=int(asr_conf.get("ncpu", 1) or 1),
        ctc_confidence=bool(asr_conf.get("ctc_confidence", False)),
    )
    backend.warmup()

    rng = np.random.default_rng(args.seed)
    # key = (识别全文, 原始短语); value = [(样本描述, 差异标签), ...]
    counter: Counter = Counter()
    samples: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    # 意图口径未命中的条目 [(key, 是否发生过替换)],循环后按频次分类。
    unrecovered: list[tuple[tuple[str, str], bool]] = []
    total = correct = corrected = synthesized = 0
    intent_total = intent_hit = literal_ok_intent_bad = 0
    # 短语 -> 预期命令:用正式链路解析短语本身(裸调速词无数字,
    # 预期为 None,即走重说闸门,替换后仍为 None 算命中)。
    expected_intents: dict = {}

    with tempfile.TemporaryDirectory(prefix="homophone_") as tmp:
        workdir = Path(tmp)
        for lang, phrase in items:
            target_phrase = canonical_target.get(phrase, phrase)
            if target_phrase not in expected_intents:
                expected_intents[target_phrase] = voice_loop.parse_intent(
                    target_phrase)["command"]
            for voice in (voices_for.get(lang) or []):
                for rate in rates:
                    digest = hashlib.sha1(
                        ("%s|%s|%s" % (phrase, voice, rate)).encode("utf-8")
                    ).hexdigest()[:16]
                    wav_path = workdir / ("%s.wav" % digest)
                    if not synthesize_isolated(phrase, wav_path, voice, rate):
                        print("[collect] 合成失败: %s (%s, rate=%d)"
                              % (phrase, voice, rate))
                        continue
                    synthesized += 1
                    speech = load_wav_mono(wav_path)
                    conditions = [("none", None, None)]  # (名称, 噪声路径, snr)
                    for kind in noise_kinds:
                        conditions += [(kind, None, snr) for snr in snrs
                                       if snr is not None]
                    for path in file_noises:
                        conditions += [(path.stem, str(path), snr) for snr in snrs
                                       if snr is not None]
                    for noise_name, noise_path, snr in conditions:
                        if noise_path is not None:
                            noise = load_wav_mono(Path(noise_path))
                        elif noise_name != "none":
                            noise = make_noise(noise_name, speech.size, rng)
                        else:
                            noise = None
                        audio = speech if noise is None else mix_snr(
                            speech, noise, snr)
                        pass_languages = english_asr_languages if lang == "en" else [str(asr_conf.get("language", "zh"))]
                        for asr_language in pass_languages:
                            if asr_language == str(asr_conf.get("language", "zh")):
                                result = backend.transcribe_array(audio)
                            else:
                                result = backend.transcribe_array_with_language(audio, asr_language)
                            print("[collect] phrase=%r asr_language=%s recognized=%r" % (phrase, asr_language, result.text), flush=True)
                            recognized = clean_asr_text(result.text)
                            expected = clean_asr_text(target_phrase)
                            total += 1
                            # 大小写不同(Stop/start)算识别正确。
                            if recognized.casefold() == expected.casefold():
                                correct += 1
                            # 纠错表生效后的正确率:走与正式链路相同的替换,
                            # 量化 asr_homophones 挽回了多少条误识别。
                            corrected_text, applied = voice_loop._normalize_asr_terms(
                                str(result.text or ""))
                            after_correction = clean_asr_text(corrected_text)
                            if after_correction.casefold() == expected.casefold():
                                corrected += 1
                            # 意图口径:替换后文本走与正式链路完全一致的
                            # parse_intent,命令命中预期即算系统表现正确。
                            # 替换后字面不等但命令命中的(念万象识别成幻想,
                            # 替换成换向)不是真实错误,字面口径会低估。
                            intent_ok = voice_loop.parse_intent(
                                corrected_text)["command"] == \
                                expected_intents.get(target_phrase)
                            intent_total += 1
                            if intent_ok:
                                intent_hit += 1
                            if recognized.casefold() == expected.casefold():
                                # 识别全对但意图未命中:多为英文多词命令的
                                # 空格/标点抖动让整词别名失配(退化成单词
                                # 别名),逐条打印供人工核查。
                                if not intent_ok:
                                    literal_ok_intent_bad += 1
                                    print("[collect] 意图未命中但识别全对:"
                                          " %r (期望 %r 命令 %s)"
                                          % (result.text, phrase,
                                             expected_intents.get(phrase)))
                                continue
                            # key 保留双方原始文本:asr_homophones 的替换与
                            # 意图匹配都发生在未清洗文本上,clean 版(去空格)
                            # 会写出打不通链路的建议条目。
                            diff = describe_substitutions(phrase, result.text)
                            key = (str(result.text or "").strip(), phrase)
                            counter[key] += 1
                            if len(samples[key]) < 3:
                                samples[key].append((
                                    "%s [voice=%s, rate=%d, noise=%s, snr=%s]"
                                    % (result.text, voice, rate, noise_name, snr),
                                    diff or "?"))
                            # 只记录意图口径真正未命中的条目(被字面/意图
                            # 挽回的不进分类),循环后解释"剩下的为什么
                            # 不加进纠错表"。
                            if not intent_ok:
                                unrecovered.append((key, bool(applied)))

    print("\n[collect] 合成 %d 条;识别 %d 次;字面完全正确 %d (%.1f%%)"
          % (synthesized, total, correct,
             100.0 * correct / total if total else 0.0))
    print("[collect] 纠错表生效后正确 %d (%.1f%%),挽回 %d 条误识别"
          % (corrected,
             100.0 * corrected / total if total else 0.0,
             corrected - correct))
    print("[collect] 意图口径:纠错表生效后命令命中预期 %d (%.1f%%)"
          % (intent_hit,
             100.0 * intent_hit / intent_total if intent_total else 0.0))
    if literal_ok_intent_bad:
        print("[collect] 其中识别全对但意图未命中 %d 条(明细见上方)"
              % literal_ok_intent_bad)
    if counter:
        print("[collect] 高频误识别(前 20):")
        for (recognized, phrase), count in counter.most_common(20):
            print("    %s -> %s  x%d" % (recognized, phrase, count))
    if unrecovered:
        # 意图口径未命中三类:替换已发生但仍解析不出/解析错(需人工
        # 看替换 key 是否误伤);稳定候选(>=min_count,等人工确认/否决);
        # 低频杂散(<min_count,噪声抖动的随机错法,加了就是过拟合)。
        replaced_still_bad = stable_pending = stray = 0
        for key, applied in unrecovered:
            if applied:
                replaced_still_bad += 1
            elif counter[key] >= args.min_count:
                stable_pending += 1
            else:
                stray += 1
        print("[collect] 意图未命中 %d 条构成:替换已发生但仍未命中"
              "(需人工核查替换 key) %d;稳定候选待人工确认 %d;"
              "低频偶发 <%d 次(噪声抖动,不建议加) %d"
              % (len(unrecovered), replaced_still_bad, stable_pending,
                 args.min_count, stray))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    suggestion = format_suggestions(counter, samples, existing, args.min_count)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(suggestion)
    print("[collect] 建议已写入 %s(人工确认后并入 config.yaml 的 asr_homophones)"
          % args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
