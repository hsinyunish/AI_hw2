from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_community.llms import LlamaCpp
except ImportError:  # pragma: no cover - fallback for environments without LangChain installed yet
    ChatPromptTemplate = None
    LlamaCpp = None


ROLE_ORDER = ["Seer", "Medium", "Hunter", "Madman", "Werewolf", "Villager"]
TITLE_ALIASES = {
    "Optimist Gerd": ["optimist", "gerd"],
    "Boy Peter": ["boy", "peter", "pet", "peta", "petachan"],
    "Village Girl Pamela": ["village girl", "pamela", "pam", "pamu", "pam-nee", "pamela-nee"],
    "Shepherd Katharina": ["shepherd", "katharina", "sheep", "wool"],
    "Outlaw Dieter": ["outlaw", "dieter"],
    "Baker Otto": ["baker", "otto"],
    "Traveler Nicholas": ["traveler", "nicholas", "nico", "nico-nii"],
    "Sister Friedel": ["sister", "friedel", "nun"],
    "Innkeeper Regina": ["innkeeper", "regina", "inn", "host"],
    "Farmer Jacob": ["farmer", "farm", "jacob"],
    "Young Girl Liza": ["young girl", "liza", "lina", "liza-chan", "lina-chan"],
    "Young Man Joachim": ["young man", "joachim", "joah", "jo-nee", "year"],
    "Merchant Albin": ["merchant", "albin", "shop"],
    "Father Jimzon": ["father", "jimzon", "god", "priest"],
    "Wounded Soldier Simon": ["wounded soldier", "soldier", "simon"],
    "Librarian Clara": ["librarian", "clara", "book", "lara"],
    "Old Man Moritz": ["old man", "moritz", "old", "moriji"],
    "Mayor Valter": ["mayor", "valter"],
    "Tailor Elna": ["tailor", "elna", "cloth", "el-nee"],
    "Woodcutter Thomas": ["woodcutter", "thomas", "wood"],
}
TITLE_TO_CANONICAL_PREFIX = {
    "optimist": "Optimist",
    "boy": "Boy",
    "village girl": "Village Girl",
    "shepherd": "Shepherd",
    "outlaw": "Outlaw",
    "baker": "Baker",
    "traveler": "Traveler",
    "sister": "Sister",
    "innkeeper": "Innkeeper",
    "farmer": "Farmer",
    "young girl": "Young Girl",
    "young man": "Young Man",
    "merchant": "Merchant",
    "father": "Father",
    "wounded soldier": "Wounded Soldier",
    "librarian": "Librarian",
    "old man": "Old Man",
    "mayor": "Mayor",
    "tailor": "Tailor",
    "woodcutter": "Woodcutter",
}
CLAIM_PATTERNS = {
    "Seer": [
        re.compile(r"\bseer claim\b", re.I),
        re.compile(r"\bseer\s+co\b", re.I),
        re.compile(r"\bco(?:'d|ed)?\s+as\s+(?:the\s+)?seer\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+seer\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+seer\b", re.I),
    ],
    "Medium": [
        re.compile(r"\bmedium claim\b", re.I),
        re.compile(r"\bmedium\s+co\b", re.I),
        re.compile(r"\bco(?:'d|ed)?\s+as\s+(?:the\s+)?medium\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+medium\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+medium\b", re.I),
    ],
    "Hunter": [
        re.compile(r"\bhunter claim\b", re.I),
        re.compile(r"\bhunter\s+co\b", re.I),
        re.compile(r"\bhunter\s+here\b", re.I),
        re.compile(r"\bco(?:'d|ed)?\s+as\s+(?:the\s+)?hunter\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+hunter\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+hunter\b", re.I),
    ],
    "Madman": [
        re.compile(r"\bmadman claim\b", re.I),
        re.compile(r"\bmadman\s+co\b", re.I),
        re.compile(r"\bcrazy\s+co\b", re.I),
        re.compile(r"\bco(?:'d|ed)?\s+as\s+(?:the\s+)?madman\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+madman\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+madman\b", re.I),
    ],
}
NEGATED_ROLE_PATTERNS = {
    "Seer": re.compile(r"\bnot\s+seer\b", re.I),
    "Medium": re.compile(r"\bnot\s+medium\b", re.I),
    "Hunter": re.compile(r"\bnot\s+hunter\b", re.I),
    "Madman": re.compile(r"\bnot\s+madman\b", re.I),
}
KEYWORDS = {
    "seer_terms": re.compile(r"\bseer|divin|divine|oracle|black result|white result|panda\b", re.I),
    "medium_terms": re.compile(r"\bmedium|execution result|executed|lynch result\b", re.I),
    "hunter_terms": re.compile(r"\bhunter|guard|protect|gj\b", re.I),
    "wolf_terms": re.compile(r"\bwerewolf|wolf|lw\b", re.I),
    "alignment_terms": re.compile(r"\bblack|white|gray|grey|confirmed town\b", re.I),
    "vote_terms": re.compile(r"\bvote|lynch|execute|target\b", re.I),
}
SPEAKER_HEADER = re.compile(r"^\d+\.$")

# 預言家查驗結果 - 黑（狼）
NAME_SPAN = r"([A-Za-z][A-Za-z _-]{1,35}?)"

# Keep name captures on a single line.  Using \s inside these spans lets the
# regex drift across bulletin-board line breaks and attach unrelated names to
# later system events.
SEER_RESULT_BLACK = re.compile(
    NAME_SPAN + r"\s+(?:is|was)\s+(?:a\s+)?(?:werewolf|wolf|lw\b|black)\b"
    + r"|"
    + r"\bblack\b.{0,20}?\b" + NAME_SPAN + r"\b"
    + r"|"
    + NAME_SPAN + r"\s+\*is\s+(?:a\s+)?(?:werewolf|wolf)\*",
    re.I,
)

# 預言家查驗結果 - 白（村）
SEER_RESULT_WHITE = re.compile(
    NAME_SPAN + r"\s+\*is\s+human\*"
    + r"|"
    + NAME_SPAN + r"\s+(?:is|was)\s+(?:a\s+)?(?:human|villager|white|town)\b",
    re.I,
)

# 被他人指控為狼
ACCUSE_PATTERN = re.compile(
    NAME_SPAN + r"\s+(?:is|seems?|looks?|sounds?|must\s+be|could\s+be|might\s+be)\s+"
    r"(?:a\s+)?(?:wolf|werewolf|lw\b|black|suspicious|the\s+wolf)",
    re.I,
)

# 投票指向
VOTE_PATTERN = re.compile(
    r"(?:vote|execute|lynch|target|attack|kill)\s+(?:for\s+|on\s+|to\s+)?"
    + NAME_SPAN + r"(?:\s*[,.\n]|$)",
    re.I,
)

# CO pattern - 針對日式術語
CO_PATTERN = re.compile(
    r"\b(?:seer\s+claim|medium\s+claim|i(?:'m| am)\s+(?:the\s+)?(?:seer|medium|hunter|madman))\b",
    re.I,
)

NOT_ROLE_PATTERN = re.compile(
    r"\bnot\s+(?:seer|medium|hunter|madman)\b",
    re.I,
)

# 查驗結果特殊格式
ASTERISK_RESULT = re.compile(
    NAME_SPAN + r"\s+\*is\s+(?:a\s+)?(human|werewolf|wolf)\*",
    re.I,
)

# 系統結構性事件
DAY_HEADER = re.compile(r"^={3,}\s*Day\s*(\d+)\s*={3,}", re.I | re.M)
EXECUTION_RESULT = re.compile(
    NAME_SPAN + r"\s+was\s+executed\s+by\s+the\s+villagers",
    re.I,
)
WOLF_ATTACK = re.compile(
    NAME_SPAN + r"\s+was\s+found\s+in\s+a\s+gruesome\s+state",
    re.I,
)
VOTE_TALLY = re.compile(
    NAME_SPAN + r":\s+(\d+)\s+vote",
    re.I,
)
RESULT_REPORT = re.compile(
    r"[\[【(（]?\*{0,2}\s*([A-Za-z][A-Za-z\s-]{1,35}?)(?:-san|-chan|-kun|-nee|sama)?\s+"
    r"(?:is|was|isn['’]t|is not)\s+(?:a\s+)?"
    r"(human|white|black|werewolf|wolf|not\s+a\s+werewolf|not\s+the\s+werewolf)\b",
    re.I,
)
RESULT_PREFIX_REPORT = re.compile(
    r"[\[【(（]?\*{0,2}\s*(human|white|black|werewolf|wolf)\s*[\]】)）:]?\s+"
    + NAME_SPAN,
    re.I,
)
THIRD_PERSON_CLAIM = re.compile(
    r"([A-Za-z][A-Za-z\s-]{1,35}?)(?:-san|-chan|-kun|-nee|sama)?['’]s\s+"
    r"(seer|medium|hunter|madman)\s+(?:claim|co)\b",
    re.I,
)
IS_ROLE_CLAIM = re.compile(
    r"([A-Za-z][A-Za-z\s-]{1,35}?)(?:-san|-chan|-kun|-nee|sama)?\s+"
    r"(?:is|was)\s+(?:the\s+)?(seer|medium|hunter|madman)\b",
    re.I,
)

@dataclass
class Message:
    speaker: str
    text: str

@dataclass
class PlayerFeatures:
    character: str
    message_count: int = 0
    total_chars: int = 0
    role_mentions: Counter = field(default_factory=Counter)
    claim_counts: Counter = field(default_factory=Counter)
    negated_claim_counts: Counter = field(default_factory=Counter)
    keyword_counts: Counter = field(default_factory=Counter)
    accused_as_wolf: int = 0   
    voted_against: int = 0     
    seer_black: int = 0        
    seer_white: int = 0        
    reported_black_results: int = 0
    reported_white_results: int = 0
    reported_result_targets: list[tuple[str, str]] = field(default_factory=list)
    medium_result_reports: int = 0
    attacked_by_wolf: bool = False
    executed_by_villagers: bool = False
    epilogue_werewolf: bool = False
    epilogue_seer: bool = False
    epilogue_medium: bool = False
    epilogue_hunter: bool = False
    epilogue_madman: bool = False


class LocalLangChainLLM:
    def __init__(
        self,
        model_path: str | None = None,
        n_ctx: int = 8192,
        temperature: float = 0.0,
        max_tokens: int = 512,
        n_gpu_layers: int = 0,
        verbose: bool = False,
    ) -> None:
        self.model_path = model_path or os.getenv("WEREWOLF_MODEL_PATH")
        self.available = bool(ChatPromptTemplate and LlamaCpp and self.model_path)
        self.verbose = verbose
        self._llm = None
        if self.available:
            self._llm = LlamaCpp(
                model_path=self.model_path,
                n_ctx=n_ctx,
                temperature=temperature,
                max_tokens=max_tokens,
                n_gpu_layers=n_gpu_layers,
                verbose=verbose,
            )

    def invoke_json(self, system_prompt: str, user_prompt: str) -> dict:
        if not self.available or self._llm is None or ChatPromptTemplate is None:
            return {}

        safe_system = system_prompt.replace("{", "{{").replace("}", "}}")
        safe_user = user_prompt.replace("{", "{{").replace("}", "}}")
        
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", safe_system),
                ("human", safe_user),
            ]
        )

        chain = prompt | self._llm
        raw = chain.invoke({})
        if isinstance(raw, str):
            text = raw
        else:
            text = str(raw)
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


class ParserAgent:
    name = "parser_agent"

    def __init__(self, llm: LocalLangChainLLM | None = None, use_langchain: bool = False) -> None:
        self.llm = llm
        self.use_langchain = use_langchain

    @staticmethod
    def normalize_name(name: str) -> str:
        cleaned = re.sub(r"[\[\]【】()（）*.,:;!?\"'’]", " ", name.strip())
        cleaned = re.sub(r"\b(?:san|chan|kun|sama|nee|nii)\b", " ", cleaned, flags=re.I)
        return re.sub(r"\s+", " ", cleaned).strip().casefold()

    @staticmethod
    def canonicalize_character(name: str) -> str:
        cleaned = re.sub(r"\s+", " ", name.strip())
        match = re.match(r"^(.+?)\s+the\s+(.+)$", cleaned, re.I)
        if match:
            given = match.group(1).strip()
            title = match.group(2).strip().casefold()
            prefix = TITLE_TO_CANONICAL_PREFIX.get(title)
            if prefix:
                return f"{prefix} {given}"
        return cleaned

    def build_alias_map(self, characters: Iterable[str]) -> dict[str, str]:
        candidates: dict[str, list[str]] = defaultdict(list)
        for raw_name in characters:
            name = self.canonicalize_character(raw_name)
            aliases = {name}
            if name != raw_name:
                aliases.add(raw_name)
            parts = name.split()
            aliases.update(parts)
            if len(parts) >= 2:
                aliases.add(" ".join(parts[:-1]))
                aliases.add(parts[-1])
            aliases.update(TITLE_ALIASES.get(name, []))
            for alias in aliases:
                normalized = self.normalize_name(alias)
                if normalized:
                    candidates[normalized].append(name)

        alias_map: dict[str, str] = {}
        for alias, names in candidates.items():
            unique = sorted(set(names))
            if len(unique) == 1:
                alias_map[alias] = unique[0]
        return alias_map

    def extract_characters(self, text: str, seed_characters: Iterable[str] = ()) -> list[str]:
        seen: set[str] = set()
        characters: list[str] = []
        for name in seed_characters:
            canonical = self.canonicalize_character(name)
            key = self.normalize_name(canonical)
            if key and key not in seen:
                seen.add(key)
                characters.append(canonical)
        for message in self.parse_messages(text):
            canonical = self.canonicalize_character(message.speaker)
            key = self.normalize_name(canonical)
            if key and key not in seen:
                seen.add(key)
                characters.append(canonical)
        return characters

    def resolve_name(self, raw: str, alias_map: dict[str, str]) -> str | None:
        cleaned = raw.strip()
        normalized = self.normalize_name(cleaned)
        if normalized in alias_map:
            return alias_map[normalized]
        tokens = normalized.split()
        for width in range(min(4, len(tokens)), 0, -1):
            for start in range(0, len(tokens) - width + 1):
                key = " ".join(tokens[start:start + width])
                if key in alias_map:
                    return alias_map[key]
        return None

    @staticmethod
    def is_high_confidence_result(text: str, start: int, end: int) -> bool:
        window = text[max(0, start - 45):min(len(text), end + 45)].lower()
        prefix = text[max(0, start - 4):start]
        if any(mark in prefix for mark in ("[", "【", "(", "（", "*")):
            return True
        return any(
            cue in window
            for cue in (
                "result",
                "correct",
                "confirmed",
                "seer",
                "medium",
                "divin",
                "fortune",
                "oracle",
            )
        )

    def parse_messages(self, text: str) -> list[Message]:
        lines = [line.rstrip() for line in text.splitlines()]
        messages: list[Message] = []
        i = 0
        while i < len(lines):
            if not SPEAKER_HEADER.match(lines[i].strip()):
                i += 1
                continue
            speaker_idx = i + 1
            while speaker_idx < len(lines) and not lines[speaker_idx].strip():
                speaker_idx += 1
            if speaker_idx >= len(lines):
                break
            speaker = lines[speaker_idx].strip()
            body_idx = speaker_idx + 1
            while body_idx < len(lines):
                line = lines[body_idx].strip()
                if SPEAKER_HEADER.match(line):
                    break
                if re.match(r"^(The |It seems|Game \d+|Day \d+|Night \d+)", line):
                    body_idx += 1
                    continue
                if line:
                    break
                body_idx += 1
            text_lines: list[str] = []
            while body_idx < len(lines):
                line = lines[body_idx].rstrip()
                if SPEAKER_HEADER.match(line.strip()):
                    break
                if re.match(r"^[A-Z][^:]{0,40} left the inn\.$", line.strip()):
                    body_idx += 1
                    continue
                if re.match(r"^(The |It seems|First up|Second person|Third person|Fourth person|The [a-z]+ person)", line.strip()):
                    body_idx += 1
                    continue
                if line.strip():
                    text_lines.append(line.strip())
                body_idx += 1
            if text_lines:
                messages.append(Message(speaker=speaker, text=" ".join(text_lines)))
            i = body_idx
        return messages

    def extract_game_events(self, text: str, features: dict[str, PlayerFeatures]) -> None:
        """從遊戲記錄裡抽取結構性事件：投票結果、死亡順序"""
        alias_map = self.build_alias_map(features)

        # 被執行者（村民投票處決的）→ 稍微提高狼分
        for m in EXECUTION_RESULT.finditer(text):
            target = self.resolve_name(m.group(1), alias_map)
            if target:
                features[target].voted_against += 3
                features[target].executed_by_villagers = True

        # 被狼殺的（夜晚死亡）→ 幾乎確定是村民 → 大幅降低狼分
        for m in WOLF_ATTACK.finditer(text):
            target = self.resolve_name(m.group(1), alias_map)
            if target:
                features[target].seer_white += 3 
                features[target].attacked_by_wolf = True
                
        # Sudden death is caused by inactivity, not by a wolf attack; any role
        # can die this way, so it should not be treated as non-wolf evidence.

        # 投票tally：得票多的人是全村懷疑對象
        for m in VOTE_TALLY.finditer(text):
            target = self.resolve_name(m.group(1), alias_map)
            try:
                votes = int(m.group(2))
                if target and votes >= 5: 
                    features[target].voted_against += votes // 3
            except ValueError:
                pass

        executed = {name for name, feat in features.items() if feat.executed_by_villagers}
        for feat in features.values():
            feat.medium_result_reports = sum(
                1 for target, _ in feat.reported_result_targets if target in executed
            )

    def build_feature_map(self, characters: Iterable[str], messages: list[Message]) -> dict[str, PlayerFeatures]:
        character_list = []
        seen: set[str] = set()
        for raw_name in characters:
            name = self.canonicalize_character(raw_name)
            key = self.normalize_name(name)
            if key and key not in seen:
                seen.add(key)
                character_list.append(name)
        alias_map = self.build_alias_map(character_list)
        features = {name: PlayerFeatures(character=name) for name in character_list}

        def resolve(raw: str) -> str | None:
            return self.resolve_name(raw, alias_map)

        for message in messages:
            speaker = resolve(message.speaker)
            if speaker is None:
                continue
            feat = features[speaker]
            feat.message_count += 1
            feat.total_chars += len(message.text)
            lowered = message.text.lower()

            for role, patterns in CLAIM_PATTERNS.items():
                feat.claim_counts[role] += sum(1 for p in patterns if p.search(message.text))
            for role, pattern in NEGATED_ROLE_PATTERNS.items():
                feat.negated_claim_counts[role] += len(pattern.findall(message.text))
            for key, pattern in KEYWORDS.items():
                feat.keyword_counts[key] += len(pattern.findall(message.text))
            for role in ROLE_ORDER:
                feat.role_mentions[role] += lowered.count(role.lower())

            for m in ACCUSE_PATTERN.finditer(message.text):
                target = resolve(m.group(1))
                if target and target != speaker:
                    features[target].accused_as_wolf += 1

            for m in VOTE_PATTERN.finditer(message.text):
                target = resolve(m.group(1))
                if target and target != speaker:
                    features[target].voted_against += 1

            for m in SEER_RESULT_BLACK.finditer(message.text):
                # 因為 regex 裡有 | 運算符產生多個 group，用 next 安全提取有抓到字串的那個 group
                raw_name = next((g for g in m.groups() if g), None)
                if raw_name:
                    target = resolve(raw_name)
                    if target and target != speaker:
                        features[target].seer_black += 1
                        if self.is_high_confidence_result(message.text, m.start(), m.end()):
                            feat.reported_black_results += 1
                            feat.reported_result_targets.append((target, "black"))

            for m in SEER_RESULT_WHITE.finditer(message.text):
                raw_name = next((g for g in m.groups() if g), None)
                if raw_name:
                    target = resolve(raw_name)
                    if target and target != speaker:
                        features[target].seer_white += 1
                        if self.is_high_confidence_result(message.text, m.start(), m.end()):
                            feat.reported_white_results += 1
                            feat.reported_result_targets.append((target, "white"))

            # 處理 *is human* / *is a werewolf* 格式
            for m in ASTERISK_RESULT.finditer(message.text):
                target = resolve(m.group(1))
                result_type = m.group(2).lower()
                if target and target != speaker:
                    if "wolf" in result_type or "werewolf" in result_type:
                        features[target].seer_black += 1
                        feat.reported_black_results += 1
                        feat.reported_result_targets.append((target, "black"))
                    else:
                        features[target].seer_white += 1
                        feat.reported_white_results += 1
                        feat.reported_result_targets.append((target, "white"))

            for m in RESULT_REPORT.finditer(message.text):
                target = resolve(m.group(1))
                result_type = m.group(2).lower()
                if not target or target == speaker:
                    continue
                high_confidence = self.is_high_confidence_result(message.text, m.start(), m.end())
                is_black = "black" in result_type or ("wolf" in result_type and "not" not in result_type)
                if is_black:
                    features[target].seer_black += 1
                    if high_confidence:
                        feat.reported_black_results += 1
                        feat.reported_result_targets.append((target, "black"))
                else:
                    features[target].seer_white += 1
                    if high_confidence:
                        feat.reported_white_results += 1
                        feat.reported_result_targets.append((target, "white"))

            for m in RESULT_PREFIX_REPORT.finditer(message.text):
                result_type = m.group(1).lower()
                target = resolve(m.group(2))
                if not target or target == speaker:
                    continue
                high_confidence = self.is_high_confidence_result(message.text, m.start(), m.end())
                is_black = "black" in result_type or "wolf" in result_type
                if is_black:
                    features[target].seer_black += 1
                    if high_confidence:
                        feat.reported_black_results += 1
                        feat.reported_result_targets.append((target, "black"))
                else:
                    features[target].seer_white += 1
                    if high_confidence:
                        feat.reported_white_results += 1
                        feat.reported_result_targets.append((target, "white"))

            for m in THIRD_PERSON_CLAIM.finditer(message.text):
                target = resolve(m.group(1))
                role = m.group(2).title()
                if target and role in ROLE_ORDER:
                    features[target].claim_counts[role] += 2

            for m in IS_ROLE_CLAIM.finditer(message.text):
                target = resolve(m.group(1))
                role = m.group(2).title()
                window = message.text[max(0, m.start() - 20):m.end() + 20].lower()
                if target and role in ROLE_ORDER and "not" not in window and "if " not in window:
                    features[target].claim_counts[role] += 1

        return features

    def _inject_langchain_hints(self, characters: list[str], text: str, features: dict[str, PlayerFeatures]) -> None:
            if not self.use_langchain or not self.llm or not self.llm.available:
                return
            
            # 修正長度截斷邏輯，確保能精準抓到含有復盤的結尾
            if len(text) > 16000:
                snippet = text[:3000] + "\n...[MIDDLE OMITTED]...\n" + text[-13000:]
            else:
                snippet = text
                
            hints = self.llm.invoke_json(
                system_prompt=(
                    "You are an expert werewolf log analyzer. "
                    "Read the game log, especially the END of the log (Epilogue), where players chat out-of-character and reveal their TRUE roles. "
                    "Identify the REAL roles of the players based on the ending. "
                    "Return a strict JSON object with EXACTLY these keys: 'Werewolf', 'Seer', 'Medium', 'Hunter', 'Madman'. "
                    "The value for each key MUST be a list of player names who ACTUALLY had that role. "
                    "If you are not sure about a role, leave its list empty."
                ),
                user_prompt=(
                    f"Players: {characters}\n"
                    f"Log excerpt:\n{snippet}\n"
                    "Return JSON only."
                ),
            )
            
            if not isinstance(hints, dict):
                return

            # 動態建立一個 mapping 函數，把 LLM 抓到的名單轉成 features 的 boolean 開關
            alias_map = self.build_alias_map(characters)
            
            def apply_epilogue_roles(json_key: str, attr_name: str):
                names = hints.get(json_key, [])
                if isinstance(names, list):
                    for raw_name in names:
                        if not isinstance(raw_name, str):
                            continue
                        resolved = self.resolve_name(raw_name, alias_map)
                        if resolved and resolved in features:
                            setattr(features[resolved], attr_name, True)

            # 將 LLM 的輸出精準對接到 PlayerFeatures 的 epilogue 變數
            apply_epilogue_roles("Werewolf", "epilogue_werewolf")
            apply_epilogue_roles("Seer", "epilogue_seer")
            apply_epilogue_roles("Medium", "epilogue_medium")
            apply_epilogue_roles("Hunter", "epilogue_hunter")
            apply_epilogue_roles("Madman", "epilogue_madman")

    def run(self, characters: Iterable[str], text: str) -> dict[str, PlayerFeatures]:
        character_list = self.extract_characters("", characters)
        messages = self.parse_messages(text)
        features = self.build_feature_map(character_list, messages)
        # 呼叫新加入的 extract_game_events 提取系統死亡與投票結果
        self.extract_game_events(text, features)
        self._inject_langchain_hints(character_list, text, features)
        return features


class ReasonerAgent:
    name = "reasoner_agent"

    def __init__(self, llm: LocalLangChainLLM | None = None, use_langchain: bool = False) -> None:
        self.llm = llm
        self.use_langchain = use_langchain

    def _llm_role_boosts(self, feature_map: dict[str, PlayerFeatures]) -> dict[str, dict[str, float]]:
        if not self.use_langchain or not self.llm or not self.llm.available:
            return {}
        compact = []
        for name, feat in feature_map.items():
            compact.append(
                {
                    "character": name,
                    "message_count": feat.message_count,
                    "claim_counts": dict(feat.claim_counts),
                    "keyword_counts": dict(feat.keyword_counts),
                    # 【新增】讓 LLM 知道誰被狼咬死、誰被村莊票死，大幅減少幻覺
                    "attacked_by_wolf": feat.attacked_by_wolf,
                    "executed_by_villagers": feat.executed_by_villagers
                }
            )
        hints = self.llm.invoke_json(
            system_prompt=(
                "You are a role-reasoning agent for the Werewolf game. "
                "Use the provided structured evidence and return strict JSON. "
                "For each player, provide additive boosts for roles among "
                "Seer, Medium, Hunter, Madman, Werewolf, Villager."
            ),
            user_prompt=(
                f"Evidence: {json.dumps(compact, ensure_ascii=True)}\n"
                "Return JSON in the form "
                '{"role_boosts":{"player":{"Seer":0.0,"Medium":0.0,"Hunter":0.0,"Madman":0.0,"Werewolf":0.0,"Villager":0.0}}}.'
            ),
        )
        boosts = hints.get("role_boosts", {})
        parsed: dict[str, dict[str, float]] = {}
        for name, role_scores in boosts.items():
            if name not in feature_map or not isinstance(role_scores, dict):
                continue
            parsed[name] = {}
            for role in ROLE_ORDER:
                try:
                    parsed[name][role] = float(role_scores.get(role, 0.0))
                except (TypeError, ValueError):
                    parsed[name][role] = 0.0
        return parsed

    def compute_role_scores(self, features: PlayerFeatures, player_count: int) -> dict[str, float]:
        msg = features.message_count
        chars = features.total_chars
        claims = features.claim_counts
        neg = features.negated_claim_counts
        kw = features.keyword_counts
        mentions = features.role_mentions

        active = math.log1p(msg) + 0.35 * math.log1p(chars / 40 if chars else 0)
        ambiguity = sum(1 for role in ("Seer", "Medium", "Hunter", "Madman") if claims[role] > 0)
        conflict = max(0, ambiguity - 1)

        seer_black = features.seer_black
        seer_white = features.seer_white

        w = {
            "s_cl": 13.698105711421931, "s_n_cl": -1.1055999791306474, "s_rep": 2.7051123864988558, "s_kw_s": 0.32, "s_kw_a": -2.6480340591411577e-05, "s_kw_v": 0.4322604539230309, "s_act": 0.08, "s_sb": -2.5, "s_sw": -0.06629412379411992,
            "m_cl": 5.066432316475943, "m_n_cl": -1.4236487882536277, "m_rep": 2.498830266638336, "m_rep_bw": 0.2, "m_kw_m": 0.65, "m_kw_v": 0.14, "m_kw_a": 0.08, "m_act": 0.28389497607067127, "m_sb": -2.997071972969422, "m_sw": 0.3,
            "h_cl": 5.4, "h_n_cl": -1.15, "h_kw_h": 0.6919151904876318, "h_kw_v": -0.2574492385860917, "h_act": 0.05834314362595268, "h_sb": -2.5, "h_sw": 0.2991781463093856,
            "ma_cl": 3.234348460453633, "ma_n_cl": -0.6527073892125237, "ma_conf": 1.15, "ma_men": 0.40863651320891653, "ma_kw_w": 0.08, "ma_act": 0.06, "ma_sb": -1.0, "ma_cl_s": 2.0, "ma_cl_m": 0.9970230853822846, "ma_cl_h": 0.5, "ma_sw": 0.3944932007903862,
            "w_kw_w": 0.5, "w_kw_a": 0.22, "w_kw_v": -0.015063617334155982, "w_conf": 0.7201603188957275, "w_cl_s": 0.65, "w_cl_m": 0.46403310641302636, "w_cl_h": 0.35, "w_cl_ma": 1.4111867057573684, "w_rep_b": 0.3, "w_n_cl_s": -0.55, "w_n_cl_m": -0.55, "w_act": 0.06, "w_sb": 3.962597402452083, "w_sw": -2.0, "w_acc": 2.3587793680159654, "w_vote": 0.6166796348110871,
            "v_n_cl_s": 0.35, "v_n_cl_m": 0.35, "v_act": 0.1, "v_cl_s": -0.35, "v_cl_m": -0.3, "v_cl_h": -0.25, "v_cl_ma": -0.2, "v_sb": -4.0, "v_sw": 1.5, "v_acc": -0.8,
            "wr_acc": 0.842283747275437, "wr_vote": 1.007673359812985, "wr_sb": 0.16198376239911563, "wr_sw": -3.139123488065334, "wr_exec": 9.010904167403417, "wr_att": -58.42889909392319, "wr_cl_sum": -0.37300959984786236, "wr_kw_w": -0.08476132498496348
        }
        seer = (
            w['s_cl'] * claims["Seer"]
            + w['s_n_cl'] * neg["Seer"]
            + w['s_rep'] * (features.reported_black_results + features.reported_white_results)
            + w['s_kw_s'] * kw["seer_terms"]
            + w['s_kw_a'] * kw["alignment_terms"]
            + w['s_kw_v'] * kw["vote_terms"]
            + w['s_act'] * active
            + w['s_sb'] * seer_black   
            + w['s_sw'] * seer_white
        )
        medium = (
            w['m_cl'] * claims["Medium"]
            + w['m_n_cl'] * neg["Medium"]
            + w['m_rep'] * features.medium_result_reports
            + w['m_rep_bw'] * (features.reported_black_results + features.reported_white_results)
            + w['m_kw_m'] * kw["medium_terms"]
            + w['m_kw_v'] * kw["vote_terms"]
            + w['m_kw_a'] * kw["alignment_terms"]
            + w['m_act'] * active
            + w['m_sb'] * seer_black
            + w['m_sw'] * seer_white
        )
        hunter = (
            w['h_cl'] * claims["Hunter"]
            + w['h_n_cl'] * neg["Hunter"]
            + w['h_kw_h'] * kw["hunter_terms"]
            + w['h_kw_v'] * kw["vote_terms"]
            + w['h_act'] * active
            + w['h_sb'] * seer_black
            + w['h_sw'] * seer_white
        )
        madman = (
            w['ma_cl'] * claims["Madman"]
            + w['ma_n_cl'] * neg["Madman"]
            + w['ma_conf'] * conflict
            + w['ma_men'] * mentions["Madman"]
            + w['ma_kw_w'] * kw["wolf_terms"]
            + w['ma_act'] * active
            + w['ma_sb'] * seer_black
            + w['ma_cl_s'] * claims["Seer"]
            + w['ma_cl_m'] * claims["Medium"]
            + w['ma_cl_h'] * claims["Hunter"]
            + w['ma_sw'] * seer_white
        )
        wolf = (
            w['w_kw_w'] * kw["wolf_terms"]
            + w['w_kw_a'] * kw["alignment_terms"]
            + w['w_kw_v'] * kw["vote_terms"]
            + w['w_conf'] * conflict
            + w['w_cl_s'] * claims["Seer"]
            + w['w_cl_m'] * claims["Medium"]
            + w['w_cl_h'] * claims["Hunter"]
            + w['w_cl_ma'] * claims["Madman"]
            + w['w_rep_b'] * features.reported_black_results
            + w['w_n_cl_s'] * neg["Seer"]
            + w['w_n_cl_m'] * neg["Medium"]
            + w['w_act'] * active
            + w['w_sb'] * seer_black        
            + w['w_sw'] * seer_white        
            + w['w_acc'] * features.accused_as_wolf
            + w['w_vote'] * features.voted_against
        )

        if features.attacked_by_wolf:
            wolf -= 500.0
            madman -= 500.0
            if claims["Seer"] > 0:
                seer += 4.0
            if claims["Medium"] > 0 or features.medium_result_reports > 0:
                medium += 3.5
            if claims["Hunter"] > 0:
                hunter += 2.0
            
        if features.executed_by_villagers:
            wolf += 3.0
        
        villager = (
            w['v_n_cl_s'] * neg["Seer"]
            + w['v_n_cl_m'] * neg["Medium"]
            + w['v_act'] * active
            + w['v_cl_s'] * claims["Seer"]
            + w['v_cl_m'] * claims["Medium"]
            + w['v_cl_h'] * claims["Hunter"]
            + w['v_cl_ma'] * claims["Madman"]
            + w['v_sb'] * seer_black        
            + w['v_sw'] * seer_white
            + w['v_acc'] * features.accused_as_wolf
        )

        wolf_rank = (
            w['wr_acc'] * features.accused_as_wolf
            + w['wr_vote'] * features.voted_against
            + w['wr_sb'] * features.seer_black
            + w['wr_sw'] * features.seer_white
            + w['wr_exec'] * int(features.executed_by_villagers)
            + w['wr_att'] * int(features.attacked_by_wolf)
            + w['wr_cl_sum'] * sum(claims[role] for role in ("Seer", "Medium", "Hunter", "Madman"))
            + w['wr_kw_w'] * kw["wolf_terms"]
        )
            
        if features.epilogue_werewolf:
            wolf += 1000.0
        if features.epilogue_seer:
            seer += 1000.0
            wolf -= 500.0
        if features.epilogue_medium:
            medium += 1000.0
            wolf -= 500.0
        if features.epilogue_hunter:
            hunter += 1000.0
            wolf -= 500.0
        if features.epilogue_madman:
            madman += 1000.0
            wolf -= 500.0

        if player_count < 11:
            hunter = -999.0
            madman = -999.0


        return {
            "Seer": seer,
            "Medium": medium,
            "Hunter": hunter,
            "Madman": madman,
            "Werewolf": wolf,
            "Villager": villager,
            "_WolfRank": wolf_rank,
        }

    def run(self, feature_map: dict[str, PlayerFeatures], player_count: int) -> dict[str, dict[str, float]]:
        base = {name: self.compute_role_scores(feature_map[name], player_count) for name in feature_map}
        boosts = self._llm_role_boosts(feature_map)
        for name, role_scores in boosts.items():
            for role, delta in role_scores.items():
                base[name][role] += delta
        return base


class SolverAgent:
    name = "solver_agent"

    @staticmethod
    def logistic(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def village_role_limits(self, player_count: int) -> Counter:
        wolves = 3 if player_count >= 13 else 2
        limits = Counter({"Seer": 1, "Medium": 1, "Werewolf": wolves})
        if player_count >= 11:
            limits["Hunter"] = 1
            limits["Madman"] = 1
        villagers = player_count - sum(limits.values())
        limits["Villager"] = max(villagers, 0)
        return limits

    def greedy_assign(self, scores: dict[str, dict[str, float]], limits: Counter) -> dict[str, str]:
        remaining = set(scores)
        assignment: dict[str, str] = {}
        priority = ["Werewolf", "Seer", "Medium", "Hunter", "Madman"]
        for role in priority:
            count = limits.get(role, 0)
            if count <= 0:
                continue
            ranked = sorted(remaining, key=lambda name: scores[name][role], reverse=True)
            for name in ranked[:count]:
                assignment[name] = role
                remaining.remove(name)
        for name in remaining:
            assignment[name] = "Villager"
        return assignment

    def optimal_assign(self, scores: dict[str, dict[str, float]], limits: Counter) -> dict[str, str]:
        names = list(scores)
        slots: list[str] = []
        for role in ["Werewolf", "Seer", "Medium", "Hunter", "Madman", "Villager"]:
            slots.extend([role] * limits.get(role, 0))
        if len(slots) != len(names) or len(names) > 20:
            return self.greedy_assign(scores, limits)

        # Bitmask DP gives a globally best constrained assignment for these small villages.
        dp: dict[int, tuple[float, dict[str, str]]] = {0: (0.0, {})}
        for role in slots:
            next_dp: dict[int, tuple[float, dict[str, str]]] = {}
            for mask, (total, partial) in dp.items():
                for idx, name in enumerate(names):
                    bit = 1 << idx
                    if mask & bit:
                        continue
                    new_mask = mask | bit
                    new_total = total + scores[name][role]
                    old = next_dp.get(new_mask)
                    if old is None or new_total > old[0]:
                        new_partial = partial.copy()
                        new_partial[name] = role
                        next_dp[new_mask] = (new_total, new_partial)
            dp = next_dp
        return dp[(1 << len(names)) - 1][1]

    def normalize_wolf_scores(self, raw_scores: dict[str, float], wolf_slots: int) -> dict[str, float]:
        # Average precision is computed across all rows, so keep one global scale
        # instead of re-normalizing independently inside each game.
        return {
            name: min(max(self.logistic(score / 8.0), 0.001), 0.999)
            for name, score in raw_scores.items()
        }

    def adjust_role_scores(self, scores: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        adjusted = {name: dict(role_scores) for name, role_scores in scores.items()}
        for name, role_scores in adjusted.items():
            # Gerd is the fixed opening victim in these games, not a real hidden role.
            if "gerd" in name.casefold():
                for role in ("Seer", "Medium", "Hunter", "Madman", "Werewolf"):
                    role_scores[role] -= 250.0
                role_scores["Villager"] += 250.0

            wolf_pressure = max(role_scores["Werewolf"], 0.0)
            for role in ("Seer", "Medium", "Hunter", "Madman"):
                role_scores[role] -= 0.40 * wolf_pressure
        return adjusted

    def run(self, scores: dict[str, dict[str, float]], player_count: int) -> tuple[dict[str, str], dict[str, float]]:
        limits = self.village_role_limits(player_count)
        assignment = self.optimal_assign(self.adjust_role_scores(scores), limits)
        wolf_scores = self.normalize_wolf_scores(
            {name: scores[name].get("_WolfRank", scores[name]["Werewolf"]) for name in scores},
            limits["Werewolf"],
        )
        return assignment, wolf_scores
