"""Industrial terminology extraction and TTS text helpers."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class TermEntry:
    canonical: str
    aliases: list[str] = field(default_factory=list)
    zh_name: str = ""
    category: str = ""
    source: str = ""
    source_url: str = ""
    priority: int = 1
    examples: list[str] = field(default_factory=list)
    tts_templates: list[str] = field(default_factory=list)

    def validate(self) -> "TermEntry":
        if not isinstance(self.canonical, str) or not self.canonical.strip():
            raise ValueError("canonical must be non-empty")
        if not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")
        return self


_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\u2600-\u27bf"
    "]+"
)

_MARKDOWN_DECORATION_RE = re.compile(r"^[\s>#*\-+`~\[\]().:：、]+|[\s>#*\-+`~\[\]().:：、]+$")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_term_text(text: str) -> str:
    """Normalize noisy industrial term text without changing Chinese content."""
    value = _clean_alias_text(text)
    value = re.sub(r"\b((?:X20|X67)[A-Z0-9]+)_([A-Z0-9.-]+)\b", r"\1-\2", value)

    replacements = [
        (r"\bAcOPOs\s*P\s*3\b", "ACOPOS P3"),
        (r"\bACOPOS\s*P\s*3\b", "ACOPOS P3"),
        (r"\bAcOPOS\s*multi\b", "ACOPOSmulti"),
        (r"\bACOPOS\s*multi\b", "ACOPOSmulti"),
        (r"\bAcOPOs?\s*trak\b", "ACOPOStrak"),
        (r"\bACOPOS\s*trak\b", "ACOPOStrak"),
        (r"\bParaID\b", "ParID"),
        (r"\bParld\b", "ParID"),
        (r"\bOPCUA\b", "OPC UA"),
        (r"\bOPC\s+UA\b", "OPC UA"),
        (r"\bModbus\s+TCP\b", "ModbusTCP"),
        (r"\bModbus\s+RTU\b", "ModbusRTU"),
        (r"\bPROFIBUS\s+DP\b", "PROFIBUS DP"),
        (r"\bPROFINET\b", "PROFINET"),
        (r"\bCAN\s*open\b", "CANopen"),
    ]
    for pattern, replacement in replacements:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return _WHITESPACE_RE.sub(" ", value).strip()


def extract_terms_from_markdown(
    markdown: str,
    source: str,
    source_url: str,
) -> list[TermEntry]:
    """Extract likely B&R/ABB industrial terms from Markdown text."""
    examples_by_alias = _collect_markdown_examples(markdown)
    entries: list[TermEntry] = []
    seen: set[tuple[str, str]] = set()

    for pattern, canonicalizer in _TERM_PATTERNS:
        for match in pattern.finditer(markdown):
            raw = match.group(0)
            canonical = canonicalizer(raw)
            if not canonical:
                continue
            canonical = normalize_term_text(canonical)
            alias = _clean_alias_text(raw)
            key = (canonical, alias)
            if key in seen:
                continue
            seen.add(key)
            examples = _examples_for_alias(alias, examples_by_alias)
            entries.append(
                TermEntry(
                    canonical=canonical,
                    aliases=[] if alias == canonical else [alias],
                    zh_name=_infer_zh_name(canonical),
                    category=_infer_category(canonical),
                    source=source,
                    source_url=source_url,
                    priority=_infer_priority(canonical),
                    examples=examples,
                    tts_templates=[],
                )
            )

    return merge_terms(entries)


def merge_terms(entries: Iterable[TermEntry]) -> list[TermEntry]:
    """Merge entries by canonical form and preserve stable field order."""
    merged: dict[str, TermEntry] = {}
    for entry in entries:
        entry.validate()
        canonical = normalize_term_text(entry.canonical)
        existing = merged.get(canonical)
        if existing is None:
            merged[canonical] = TermEntry(
                canonical=canonical,
                aliases=_unique(
                    _clean_alias_text(alias)
                    for alias in entry.aliases
                    if _clean_alias_text(alias) and _clean_alias_text(alias) != canonical
                ),
                zh_name=entry.zh_name,
                category=entry.category,
                source=entry.source,
                source_url=entry.source_url,
                priority=entry.priority,
                examples=_unique(entry.examples),
                tts_templates=_unique(entry.tts_templates),
            )
            continue

        category = existing.category or entry.category
        zh_name = existing.zh_name or entry.zh_name
        if _should_prefer_metadata(entry, existing):
            category = entry.category or category
            zh_name = entry.zh_name or zh_name

        merged[canonical] = TermEntry(
            canonical=canonical,
            aliases=_unique([*existing.aliases, *entry.aliases]),
            zh_name=zh_name,
            category=category,
            source=_join_unique(existing.source, entry.source),
            source_url=_join_unique(existing.source_url, entry.source_url),
            priority=max(existing.priority, entry.priority),
            examples=_unique([*existing.examples, *entry.examples]),
            tts_templates=_unique([*existing.tts_templates, *entry.tts_templates]),
        )
    return [merged[key] for key in sorted(merged)]


def generate_tts_templates(entry: TermEntry) -> list[str]:
    """Generate deterministic Chinese industrial ASR sentences for one term."""
    term = entry.canonical
    category = entry.category or _infer_category(term)
    if category == "station":
        return [
            f"把小车移动到 {term}",
            f"查询 {term} 当前状态",
            f"{term} 有小车占位吗",
            f"检查 {term} 的运行报警",
        ]
    if category == "process.measurement":
        return [
            f"现在 {term} 是多少",
            f"查询 {term} 趋势",
            f"{term} 超出范围怎么处理",
            f"记录当前 {term}",
        ]
    if category.startswith("process.tablet"):
        return [
            f"检查 {term} 是否安装到位",
            f"{term} 调整时需要注意什么",
            f"更换 {term} 后重新启动设备",
            f"查询 {term} 的维护步骤",
        ]
    if category == "assistant.wakeup":
        return [
            f"你好 {term} 查询设备状态",
            f"{term} 帮我检查当前报警",
            f"你好 {term} 打开运动控制诊断",
            f"{term} 查询生产线运行状态",
        ]
    if category.startswith("hardware.sealing"):
        return [
            f"什么时候需要更换 {term}",
            f"检查 {term} 是否磨损",
            f"{term} 安装不到位会有什么影响",
            f"查询 {term} 的维护记录",
        ]
    if category == "alarm.error":
        return [
            f"查询 {term} 的原因是什么",
            f"{term} 报警应该怎么处理",
            f"现场出现 {term} 时帮我排查",
            f"这个 {term} 和编码器有没有关系",
        ]
    if category == "communication.protocol":
        return [
            f"{term} 客户端无法连接 PLC 怎么处理",
            f"检查 {term} 通信状态是否正常",
            f"{term} 网络中断后需要重新连接",
            f"帮我查看 {term} 的诊断信息",
        ]
    if category == "parameter":
        return [
            f"写入 {term} 时提示超出范围怎么办",
            f"查询 {term} 的当前数值",
            f"把 {term} 参数改回默认值",
            f"{term} 配置错误应该怎么排查",
        ]
    if category.startswith("hardware"):
        return [
            f"{term} 模块无法识别应该怎么排查",
            f"检查 {term} 的接线和状态灯",
            f"更换 {term} 后需要重新下载配置吗",
            f"查询 {term} 的硬件诊断信息",
        ]
    if category.startswith("software") or category == "control.library":
        return [
            f"在 {term} 里打开项目诊断",
            f"{term} 下载程序失败怎么处理",
            f"帮我查询 {term} 的版本信息",
            f"{term} 配置完成后需要重启控制器吗",
        ]
    return [
        f"查询 {term} 的使用方法",
        f"{term} 报错应该怎么排查",
        f"帮我检查 {term} 的运行状态",
        f"现场需要重新配置 {term}",
    ]


def write_terms_jsonl(path: str | Path, entries: Iterable[TermEntry]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for entry in entries:
            entry.validate()
            file.write(json.dumps(asdict(entry), ensure_ascii=False))
            file.write("\n")


def read_terms_jsonl(path: str | Path) -> list[TermEntry]:
    rows: list[TermEntry] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(TermEntry(**json.loads(line)).validate())
    return rows


def write_tts_csv(path: str | Path, entries: Iterable[TermEntry]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["canonical", "category", "priority", "text", "source"],
        )
        writer.writeheader()
        for entry in entries:
            entry.validate()
            templates = entry.tts_templates or generate_tts_templates(entry)
            for text in _unique(templates):
                writer.writerow(
                    {
                        "canonical": entry.canonical,
                        "category": entry.category,
                        "priority": entry.priority,
                        "text": text,
                        "source": entry.source,
                    }
                )


def _canonical_acopos(raw: str) -> str:
    normalized = normalize_term_text(raw)
    if re.search(r"trak", normalized, flags=re.IGNORECASE):
        return "ACOPOStrak"
    if re.search(r"multi", normalized, flags=re.IGNORECASE):
        return "ACOPOSmulti"
    if re.search(r"P\s*3", normalized, flags=re.IGNORECASE):
        return "ACOPOS P3"
    if re.search(r"D\s*1", normalized, flags=re.IGNORECASE):
        return "ACOPOS D1"
    if re.search(r"6\s*D", normalized, flags=re.IGNORECASE):
        return "ACOPOS 6D"
    if re.search(r"motor", normalized, flags=re.IGNORECASE):
        return "ACOPOSmotor"
    if re.search(r"inverter", normalized, flags=re.IGNORECASE):
        return "ACOPOSinverter"
    if re.search(r"micro", normalized, flags=re.IGNORECASE):
        return "ACOPOSmicro"
    return "ACOPOS"


def _canonical_parid(raw: str) -> str:
    number = re.search(r"\d+", raw)
    if number:
        return f"ParID {number.group(0)}"
    return "ParID"


def _canonical_error(raw: str) -> str:
    number = re.search(r"-?\d{3,10}", raw)
    if not number:
        return ""
    return f"Error {number.group(0)}"


def _canonical_known(raw: str) -> str:
    return normalize_term_text(raw)


def _clean_alias_text(text: str) -> str:
    value = _EMOJI_RE.sub("", str(text))
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = value.replace("`", "").replace("*", "")
    value = _MARKDOWN_DECORATION_RE.sub("", value)
    return _WHITESPACE_RE.sub(" ", value).strip()


_TERM_PATTERNS: list[tuple[re.Pattern[str], Callable[[str], str]]] = [
    (re.compile(r"\bAc?O?P?OS\s*trak\b|\bACOPOS\s*trak\b|\bACOPOStrak\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bAc?O?P?OS\s*multi\b|\bACOPOSmulti\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bAc?O?P?OS\s*P\s*3\b|\bACOPOS\s*P\s*3\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bACOPOS\s*D\s*1\b|\bACOPOSD1\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bACOPOS\s*6\s*D\b|\bACOPOS6D\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bACOPOS(?:motor|inverter|micro)\b", re.IGNORECASE), _canonical_acopos),
    (re.compile(r"\bPar(?:a?ID|l[dD])(?:\s*\d+)?\b", re.IGNORECASE), _canonical_parid),
    (re.compile(r"\bAutomation\s+Studio\b", re.IGNORECASE), _canonical_known),
    (re.compile(r"\bAutomation\s+Runtime\b", re.IGNORECASE), _canonical_known),
    (
        re.compile(
            r"\bmapp\s*(?:View|Services|Motion|Cockpit|Framework|AlarmX|Recipe|UserX|Report|PackML|Robotics|Temperature|Technology|Audit|Energy)\b",
            re.IGNORECASE,
        ),
        _canonical_known,
    ),
    (re.compile(r"\bPOWERLINK\b", re.IGNORECASE), lambda _raw: "POWERLINK"),
    (re.compile(r"\bOPC\s*UA\b", re.IGNORECASE), lambda _raw: "OPC UA"),
    (re.compile(r"\bModbus\s*TCP\b", re.IGNORECASE), lambda _raw: "ModbusTCP"),
    (re.compile(r"\bModbus\s*RTU\b", re.IGNORECASE), lambda _raw: "ModbusRTU"),
    (re.compile(r"\bCAN\s*open\b", re.IGNORECASE), lambda _raw: "CANopen"),
    (re.compile(r"\bPROFIBUS\s*DP\b", re.IGNORECASE), lambda _raw: "PROFIBUS DP"),
    (re.compile(r"\bPROFINET\b", re.IGNORECASE), lambda _raw: "PROFINET"),
    (re.compile(r"\bEtherCAT\b", re.IGNORECASE), lambda _raw: "EtherCAT"),
    (re.compile(r"\bEthernet\s*/?\s*IP\b", re.IGNORECASE), lambda _raw: "Ethernet/IP"),
    (re.compile(r"\bTCP\s*/?\s*IP\b", re.IGNORECASE), lambda _raw: "TCP/IP"),
    (re.compile(r"\bMQTT\b", re.IGNORECASE), lambda _raw: "MQTT"),
    (re.compile(r"\bPVI\b", re.IGNORECASE), lambda _raw: "PVI"),
    (re.compile(r"\bPLCopen\b", re.IGNORECASE), lambda _raw: "PLCopen"),
    (re.compile(r"\bMC_[A-Za-z0-9_]+\b"), _canonical_known),
    (re.compile(r"\bAs[A-Z][A-Za-z0-9_]+\b"), _canonical_known),
    (re.compile(r"\bMp[A-Z][A-Za-z0-9_]+\b"), _canonical_known),
    (re.compile(r"\bX20[A-Z0-9_.-]*\b"), _canonical_known),
    (re.compile(r"\bX67[A-Z0-9_.-]*\b"), _canonical_known),
    (re.compile(r"\b8[A-Z]{2,}[A-Z0-9_.-]*\d[A-Z0-9_.-]*\b"), _canonical_known),
    (re.compile(r"(?:Error|Warning|报警号|报警|报错|错误码)\s*[:：#号]?\s*-?\d{3,10}", re.IGNORECASE), _canonical_error),
    (re.compile(r"-?\d{3,10}\s*[A-Za-z_]*(?:Error|Warning|报警号|报警|报错|错误码)", re.IGNORECASE), _canonical_error),
]


def _collect_markdown_examples(markdown: str) -> list[str]:
    examples: list[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if re.match(r"^#{1,6}\s+\S", stripped):
            examples.append(normalize_term_text(re.sub(r"^#{1,6}\s+", "", stripped)))
        for label in re.findall(r"\[([^\]]+)\]\([^)]+\)", stripped):
            examples.append(normalize_term_text(label))
        for code in re.findall(r"`([^`]+)`", stripped):
            examples.append(normalize_term_text(code))
    return _unique(example for example in examples if example)


def _examples_for_alias(alias: str, examples: Iterable[str]) -> list[str]:
    alias_lower = alias.lower()
    matched = [example for example in examples if alias_lower in example.lower()]
    return matched[:3]


def _infer_category(canonical: str) -> str:
    if re.fullmatch(r"Error\s+-?\d{3,10}", canonical):
        return "alarm.error"
    if canonical.startswith("ParID"):
        return "parameter"
    if canonical in {"POWERLINK", "OPC UA", "ModbusTCP", "ModbusRTU", "CANopen", "PROFIBUS DP", "PROFINET", "EtherCAT", "Ethernet/IP", "TCP/IP", "MQTT", "PVI"}:
        return "communication.protocol"
    if canonical in {"Automation Studio", "Automation Runtime"}:
        return "software.platform"
    if canonical.startswith("mapp"):
        return "software.mapp"
    if canonical in {"PLCopen"} or canonical.startswith(("MC_", "As", "Mp")):
        return "control.library"
    if canonical.startswith(("X20", "X67")):
        return "hardware.io"
    if re.match(r"^8[A-Z]{2,}", canonical):
        return "hardware.drive"
    if canonical == "ACOPOStrak":
        return "product.motion.transport"
    if canonical.startswith("ACOPOS"):
        return "product.motion.drive"
    return "industrial.term"


def _should_prefer_metadata(candidate: TermEntry, existing: TermEntry) -> bool:
    if not candidate.category:
        return False
    if existing.category.startswith("seed.") and not candidate.category.startswith("seed."):
        return True
    if candidate.priority > existing.priority and not candidate.category.startswith("seed."):
        return True
    return False


def _infer_priority(canonical: str) -> int:
    if canonical in {"ACOPOStrak", "ACOPOSmulti", "ACOPOS P3", "ParID", "Automation Studio", "mappView"}:
        return 5
    if _infer_category(canonical) in {"communication.protocol", "software.platform"}:
        return 4
    if _infer_category(canonical).startswith("hardware"):
        return 3
    if _infer_category(canonical) == "alarm.error":
        return 2
    return 1


def _infer_zh_name(canonical: str) -> str:
    names = {
        "ACOPOStrak": "贝加莱柔性传输系统",
        "ACOPOSmulti": "贝加莱多轴伺服驱动系统",
        "ACOPOS P3": "贝加莱伺服驱动器",
        "Automation Studio": "贝加莱自动化开发环境",
        "Automation Runtime": "贝加莱自动化运行时",
        "mappView": "贝加莱可视化组件",
        "mappServices": "贝加莱 mapp 服务",
        "POWERLINK": "实时以太网通信协议",
        "OPC UA": "工业互联通信协议",
        "ParID": "参数 ID",
    }
    if canonical.startswith("ParID"):
        return "参数 ID"
    if canonical.startswith("Error"):
        return "报警或错误码"
    return names.get(canonical, "")


def _join_unique(left: str, right: str) -> str:
    values: list[str] = []
    for value in [left, right]:
        for item in str(value).split("; "):
            item = item.strip()
            if item and item not in values:
                values.append(item)
    return "; ".join(values)


def _unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
