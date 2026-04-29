from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_community.llms import LlamaCpp
except ImportError:  # pragma: no cover - fallback for environments without LangChain installed yet
    ChatPromptTemplate = None
    LlamaCpp = None


ROLE_ORDER = ["Seer", "Medium", "Hunter", "Madman", "Werewolf", "Villager"]
CLAIM_PATTERNS = {
    "Seer": [
        re.compile(r"\bseer claim\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+seer\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+seer\b", re.I),
    ],
    "Medium": [
        re.compile(r"\bmedium claim\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+medium\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+medium\b", re.I),
    ],
    "Hunter": [
        re.compile(r"\bhunter claim\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+the\s+hunter\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+hunter\b", re.I),
    ],
    "Madman": [
        re.compile(r"\bi(?:'m| am)?\s+the\s+madman\b", re.I),
        re.compile(r"\bi(?:'m| am)?\s+madman\b", re.I),
    ],
}
NEGATED_ROLE_PATTERNS = {
    "Seer": re.compile(r"\bnot\s+seer\b", re.I),
    "Medium": re.compile(r"\bnot\s+medium\b", re.I),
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
SEER_RESULT_BLACK = re.compile(
    r"([\w][\w\s]{1,30}?)\s+(?:is|was)\s+(?:a\s+)?(?:werewolf|wolf|lw\b|black)\b"
    r"|"
    r"\bblack\b.{0,20}?\b([\w][\w\s]{1,30}?)\b"
    r"|"
    r"([\w][\w\s]{1,30}?)\s+\*is\s+(?:a\s+)?(?:werewolf|wolf)\*",
    re.I,
)

# 預言家查驗結果 - 白（村）
SEER_RESULT_WHITE = re.compile(
    r"([\w][\w\s]{1,30}?)\s+\*is\s+human\*"
    r"|"
    r"([\w][\w\s]{1,30}?)\s+(?:is|was)\s+(?:a\s+)?(?:human|villager|white|town)\b",
    re.I,
)

# 被他人指控為狼
ACCUSE_PATTERN = re.compile(
    r"([\w][\w\s]{1,30}?)\s+(?:is|seems?|looks?|sounds?|must\s+be|could\s+be|might\s+be)\s+"
    r"(?:a\s+)?(?:wolf|werewolf|lw\b|black|suspicious|the\s+wolf)",
    re.I,
)

# 投票指向
VOTE_PATTERN = re.compile(
    r"(?:vote|execute|lynch|target|attack|kill)\s+(?:for\s+|on\s+|to\s+)?"
    r"([\w][\w\s]{1,30}?)(?:\s*[,.\n]|$)",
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
    r"([\w][\w\s]{1,25}?)\s+\*is\s+(?:a\s+)?(human|werewolf|wolf)\*",
    re.I,
)

# 系統結構性事件
DAY_HEADER = re.compile(r"^={3,}\s*Day\s*(\d+)\s*={3,}", re.I | re.M)
EXECUTION_RESULT = re.compile(
    r"([\w][\w\s]{1,30}?)\s+was\s+executed\s+by\s+the\s+villagers",
    re.I,
)
WOLF_ATTACK = re.compile(
    r"([\w][\w\s]{1,30}?)\s+was\s+found\s+in\s+a\s+gruesome\s+state",
    re.I,
)
VOTE_TALLY = re.compile(
    r"([\w][\w\s]{1,30}?):\s+(\d+)\s+vote",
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
        return re.sub(r"\s+", " ", name.strip()).casefold()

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
        normalized_to_name = {
            self.normalize_name(name): name for name in features
        }

        def resolve(raw: str) -> str | None:
            cleaned = raw.strip()
            candidate = normalized_to_name.get(self.normalize_name(cleaned))
            if candidate:
                return candidate
            for token in reversed(cleaned.split()):
                m = normalized_to_name.get(self.normalize_name(token))
                if m:
                    return m
            return None

        # 被執行者（村民投票處決的）→ 稍微提高狼分
        for m in EXECUTION_RESULT.finditer(text):
            target = resolve(m.group(1))
            if target:
                features[target].voted_against += 3
                features[target].executed_by_villagers = True

        # 被狼殺的（夜晚死亡）→ 幾乎確定是村民 → 大幅降低狼分
        for m in WOLF_ATTACK.finditer(text):
            target = resolve(m.group(1))
            if target:
                features[target].seer_white += 3 
                features[target].attacked_by_wolf = True
                
        for m in re.finditer(r"([\w][\w\s]{1,30}?)\s+suddenly\s+died", text, re.I):
            target = resolve(m.group(1))
            if target:
                features[target].attacked_by_wolf = True

        # 投票tally：得票多的人是全村懷疑對象
        for m in VOTE_TALLY.finditer(text):
            target = resolve(m.group(1))
            try:
                votes = int(m.group(2))
                if target and votes >= 5: 
                    features[target].voted_against += votes // 3
            except ValueError:
                pass

    def build_feature_map(self, characters: Iterable[str], messages: list[Message]) -> dict[str, PlayerFeatures]:
        normalized_to_name = {self.normalize_name(name): name for name in characters}
        features = {name: PlayerFeatures(character=name) for name in characters}

        def resolve(raw: str) -> str | None:
            cleaned = raw.strip()
            candidate = normalized_to_name.get(self.normalize_name(cleaned))
            if candidate:
                return candidate
            tokens = cleaned.split()
            for token in reversed(tokens):
                match = normalized_to_name.get(self.normalize_name(token))
                if match:
                    return match
            return None

        for message in messages:
            speaker = normalized_to_name.get(self.normalize_name(message.speaker))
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

            for m in SEER_RESULT_WHITE.finditer(message.text):
                raw_name = next((g for g in m.groups() if g), None)
                if raw_name:
                    target = resolve(raw_name)
                    if target and target != speaker:
                        features[target].seer_white += 1

            # 處理 *is human* / *is a werewolf* 格式
            for m in ASTERISK_RESULT.finditer(message.text):
                target = resolve(m.group(1))
                result_type = m.group(2).lower()
                if target and target != speaker:
                    if "wolf" in result_type or "werewolf" in result_type:
                        features[target].seer_black += 1
                    else:
                        features[target].seer_white += 1

        return features

    def _inject_langchain_hints(self, characters: list[str], text: str, features: dict[str, PlayerFeatures]) -> None:
        if not self.use_langchain or not self.llm or not self.llm.available:
            return
        
        if len(text) > 12000:
            snippet = text[:4000] + "\n...[MIDDLE OMITTED]...\n" + text[-8000:]
        if len(text) > 18000:
            snippet = text[:2000] + "\n...[MIDDLE OMITTED]...\n" + text[-14000:]
        else:
            snippet = text
            
        hints = self.llm.invoke_json(
            system_prompt=(
                "You are a werewolf-log parser agent. "
                "Extract only high-confidence structured hints. "
                "Pay special attention to the END of the log where players often reveal their true roles in the epilogue. "
                "Return strict JSON with keys: role_claims, suspicious_wolves, trusted_towns. "
                "Each key maps player names to integer scores (0-10)."
                "You are an expert werewolf log analyzer. "
                "Read the game log, especially the END of the log (Epilogue), where players chat out-of-character and reveal their TRUE roles. "
                "Identify the REAL roles of the players based on the ending. "
                "Return a JSON object with these keys: 'werewolves', 'seer', 'medium', 'hunter', 'madman'. "
                "The value for each key MUST be a list of player names who ACTUALLY had that role."
            ),
            user_prompt=(
                f"Players: {characters}\n"
                f"Log excerpt:\n{snippet}\n"
                "Return JSON only."
            ),
        )
        role_claims = hints.get("role_claims", {})
        if isinstance(role_claims, dict):
            for role, name_scores in role_claims.items():
                if role not in ROLE_ORDER:
                    continue
                if not isinstance(name_scores, dict):
                    continue
                for name, value in name_scores.items():
                    if name in features:
                        try:
                            features[name].claim_counts[role] += int(value)
                        except (TypeError, ValueError):
                            pass

        suspicious_wolves = hints.get("suspicious_wolves", {})
        if isinstance(suspicious_wolves, dict):
            for name, value in suspicious_wolves.items():
                if name in features:
                    try:
                        features[name].keyword_counts["wolf_terms"] += int(value)
                    except (TypeError, ValueError):
                        pass

        trusted_towns = hints.get("trusted_towns", {})
        if isinstance(trusted_towns, dict):
            for name, value in trusted_towns.items():
                if name in features:
                    try:
                        features[name].keyword_counts["alignment_terms"] += int(value)
                    except (TypeError, ValueError):
                        pass

    def run(self, characters: Iterable[str], text: str) -> dict[str, PlayerFeatures]:
        character_list = list(characters)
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

        seer = (
            4.5 * claims["Seer"]
            - 1.2 * neg["Seer"]
            + 0.55 * kw["seer_terms"]
            + 0.18 * kw["alignment_terms"]
            + 0.08 * kw["vote_terms"]
            + 0.15 * active
            - 2.50 * seer_black   
            + 0.30 * seer_white
        )
        medium = (
            4.0 * claims["Medium"]
            - 1.0 * neg["Medium"]
            + 0.65 * kw["medium_terms"]
            + 0.14 * kw["vote_terms"]
            + 0.08 * kw["alignment_terms"]
            + 0.10 * active
            - 2.50 * seer_black
            + 0.30 * seer_white
        )
        hunter = (
            3.8 * claims["Hunter"]
            + 0.85 * kw["hunter_terms"]
            + 0.10 * kw["vote_terms"]
            + 0.10 * active
            - 2.50 * seer_black
            + 0.30 * seer_white
        )
        madman = (
            3.3 * claims["Madman"]
            + 1.15 * conflict
            + 0.20 * mentions["Madman"]
            + 0.08 * kw["wolf_terms"]
            + 0.06 * active
            - 1.00 * seer_black   
        )
        wolf = (
            0.50 * kw["wolf_terms"]
            + 0.22 * kw["alignment_terms"]
            + 0.15 * kw["vote_terms"]
            + 0.75 * conflict
            + 0.65 * claims["Seer"]
            + 0.40 * claims["Medium"]
            + 0.35 * claims["Hunter"]
            + 1.25 * claims["Madman"]
            - 0.55 * neg["Seer"]
            - 0.55 * neg["Medium"]
            + 0.06 * active
            + 4.00 * seer_black        
            - 2.00 * seer_white        
            + 1.80 * features.accused_as_wolf
            + 0.60 * features.voted_against
        )

        if features.attacked_by_wolf:
            wolf -= 500.0
            madman -= 500.0
            
        if features.executed_by_villagers:
            wolf += 3.0
            madman += 1.0
            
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

        villager = (
            0.35 * neg["Seer"]
            + 0.35 * neg["Medium"]
            + 0.10 * active
            - 0.35 * claims["Seer"]
            - 0.30 * claims["Medium"]
            - 0.25 * claims["Hunter"]
            - 0.20 * claims["Madman"]
            - 4.00 * seer_black        
            + 1.50 * seer_white
            - 0.80 * features.accused_as_wolf
        )

        return {
            "Seer": seer,
            "Medium": medium,
            "Hunter": hunter,
            "Madman": madman,
            "Werewolf": wolf,
            "Villager": villager,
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

    def normalize_wolf_scores(self, raw_scores: dict[str, float], wolf_slots: int) -> dict[str, float]:
        ordered = sorted(raw_scores, key=raw_scores.get, reverse=True)
        score_values = list(raw_scores.values())
        min_score = min(score_values)
        max_score = max(score_values)
        normalized = {}
        total = max(len(ordered) - 1, 1)
        rank_map = {name: idx for idx, name in enumerate(ordered)}
        threshold = raw_scores[ordered[min(max(wolf_slots - 1, 0), len(ordered) - 1)]]
        for name, score in raw_scores.items():
            score_norm = 0.5 if max_score == min_score else (score - min_score) / (max_score - min_score)
            rank_norm = 1.0 - (rank_map[name] / total)
            slot_norm = self.logistic((score - threshold) / 1.5)
            blended = 0.45 * slot_norm + 0.35 * score_norm + 0.20 * rank_norm
            normalized[name] = min(max(blended, 0.001), 0.999)
        return normalized

    def run(self, scores: dict[str, dict[str, float]], player_count: int) -> tuple[dict[str, str], dict[str, float]]:
        limits = self.village_role_limits(player_count)
        assignment = self.greedy_assign(scores, limits)
        wolf_scores = self.normalize_wolf_scores(
            {name: scores[name]["Werewolf"] for name in scores},
            limits["Werewolf"],
        )
        return assignment, wolf_scores