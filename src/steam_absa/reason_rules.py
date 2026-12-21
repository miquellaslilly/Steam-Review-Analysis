"""Locate reasons stated in English review sentences without generating text."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ReasonSpan:
    start: int
    end: int
    effect_start: int
    effect_end: int
    method: str
    aspect: str | None = None
    sentiment: str | None = None

    @property
    def evidence_start(self) -> int:
        return min(self.start, self.effect_start)

    @property
    def evidence_end(self) -> int:
        return max(self.end, self.effect_end)


CONNECTOR = re.compile(r"\b(?:because(?:\s+of)?|due to|thanks to|owing to|on account of)\b", re.I)
BOUNDARY = re.compile(r"[;；]|,?\s+\b(?:but|however|whereas|although|yet)\b\s+|,\s+(?:while|except|even though)\b\s+"
                      r"|,?\s+and\s+(?=(?:i|we)\s+(?:like|love|hate|dislike|enjoy|recommend)\b)", re.I)
RESULT = re.compile(r"\b(?:so|therefore|as a result)\s*,?\s+(?=(?:i|we|you|it|that|this|the|they)\b)", re.I)
MAKE_EFFECT = re.compile(
    r"\b(?:makes?|made|making)\s+(?:(?:me|us)\s+(?:(?:want to|have to)\s+)?(?:quit|stop playing|refund)"
    r"|(?:it|this|(?:this |the )?(?:game|experience|gameplay|movement|controls?|camera|combat|story|levels?))"
    r"\s+(?:(?:a|an|feel|look|run|really|very|much|more|less|almost|nearly|pretty)\s+){0,4}"
    r"(?:unplayable|playable|fun|boring|tedious|frustrating|annoying|clunky|smooth|harder|easier|difficult|"
    r"enjoyable|satisfying|worth (?:playing|buying)|precise|immersive))\b", re.I,
)
CHANGE_EFFECT = re.compile(
    r"\b(?:ruin(?:s|ed|ing)?|breaks|broke|improv(?:es|ed|ing)|enhanc(?:es|ed|ing))\s+"
    r"(?:(?:the|this|its)\s+)?(?:performance|controls|camera|combat|gameplay|experience|pacing|story|game)\b", re.I,
)
EVALUATION = re.compile(
    r"\b(?:recommend\w*|worth|love\w*|lik(?:e|es|ed|ing)|enjoy\w*|prefer\w*|hate\w*|dislik\w*|quit|refund\w*|"
    r"great|good|bad|better|worse|best|worst|excellent|awful|terrible|ugly|beautiful|fun|bor\w*|"
    r"frustrat\w*|annoy\w*|disappoint\w*|playable|unplayable|clunky|janky|smooth|satisf\w*|"
    r"challeng\w*|hard|easy|difficult|easier|harder|confus\w*|tedi\w*|catchy|average|fine|"
    r"reward\w*|ruin\w*|breaks?|broke|improv\w*|enhanc\w*|immers\w*|exhaust\w*|unresponsive|broken)\b", re.I,
)
RECOMMENDATION = re.compile(r"\b(?:recommend(?:ed|ing)?|worth (?:it|buying|playing|the price)|"
                            r"would(?:n['’]t)? buy|would not buy|(?:got|requested|want) a refund)\b", re.I)
HEDGE = re.compile(r"\b(?:maybe|perhaps|probably|possibly|i (?:guess|suspect|assume))\b[^,;.!?]{0,18}$", re.I)
GENERIC = re.compile(
    r"(?:of\s+)?(?:(?:that|this|it|them|so|reasons?|some reasons?|whatever|yes|no|reasons unknown)"
    r"|(?:a\s+)?(?:good|bad|great|nice|cool|fun|boring|terrible) game"
    r"|(?:(?:it|this|that|they|the game)\s+(?:is|are|was|were|feels?)|it['’]?s)\s+(?:(?:just|very|so|really|still)\s+)*"
    r"(?:(?:a\s+)?(?:good|bad|great|nice|cool|fun|boring|terrible)(?:\s+game)?|the best))", re.I,
)
NEGATION = re.compile(r"\b(?:no|never|not|without|doesn['’]t|don['’]t|didn['’]t)\s+(?:\w+\s+){0,2}$", re.I)
VAGUE_SUBJECT = re.compile(r"\b(?:and|or|it|they|to|being|is|was|be|has|would|could|simply|just)\s*$|"
                           r"\b(?:this|that) (?:quality|reason|thing)\b|^whether\b", re.I)
SHORT_CAUSE = re.compile(r"(?:lag|crashes|stuttering|grinding|microtransactions|paywalls|backtracking)", re.I)

ASPECT_CUES = {
    "audio": r"sound effects?|audio|voice acting|volume",
    "camera": r"camera|view angle|camera shake",
    "controls": r"controls?|input lag|controller|buttons?|keyboard|keybind\w*|remap\w*",
    "difficulty": r"difficult(?:y)?|challeng\w*|hard(?:er|est)?|eas(?:y|ier|iest)|checkpoints?",
    "gameplay": r"gameplay|platforming|combat|puzzles?|game mechanics?|movement|parkour|jump(?:s|ing)?|dashing|boss fights?",
    "graphics": r"graphics|visuals?|pixel art|art style|animat\w*|colour palette|color palette|sprites?",
    "humor": r"humo[u]?r|jokes?|gags?|funny",
    "interface": r"interface|HUD|menus?|mini[- ]?map|tooltips?",
    "length": r"length|too short|too long|(?:\d+|few) hours?",
    "levels": r"level(?:s| design)|stages?|checkpoints?|rooms?|map layout",
    "monetization": r"price|pricing|microtransactions?|paywalls?|payments?|paid DLC|pay to|loot boxes?|cost",
    "multiplayer": r"multiplayer|co[- ]?op|split[- ]screen|matchmaking|netcode",
    "music": r"music|soundtrack|songs?|sound track|main theme",
    "performance": r"performance|FPS|frames?|frame[- ]?rate|crash\w*|stutter\w*|load(?:ing)? times?|laggy",
    "physics": r"physics|collision|knockback|hitboxes?|gravity|momentum",
    "replayability": r"replay\w*|new game plus|new game\+|multiple endings",
    "story": r"story(?:line)?|plot|writ(?:ing|ten)|characters?|narrative|dialogue|ending",
    "support": r"updates?|patch(?:es)?|developer support|Steam Deck|Linux port|Workshop",
    "technical quality": r"performance|FPS|frame[- ]?rate|crash\w*|stutter\w*|bug\w*|glitch\w*",
}
CUES = {aspect: re.compile(r"\b(?:" + pattern + r")\b", re.I) for aspect, pattern in ASPECT_CUES.items()}

DETAILS = (
    ("performance", "negative", r"(?:constant |frequent |repeated )?(?:FPS|frame[- ]?rate) drops?"
                                  r"|(?:crash(?:es|ed|ing)|freez(?:es|ing)|stutter(?:s|ed|ing)?)"
                                  r"\s+(?:on|at|while|when|during|every time)\s+[^,;.!?]+"),
    ("performance", "positive", r"(?:no|without) (?:FPS drops?|crashes|stutters)|(?:stable|steady) \d+ FPS"),
    ("controls", "negative", r"(?:input|controller) lag|(?:buttons?|inputs?|jump key) (?:do(?:es)? not|don['’]t|doesn['’]t) register"),
    ("controls", "positive", r"(?:fully )?remappable (?:keys|buttons|controls)|(?:can|able to) rebind (?:the |your )?keys"),
    ("camera", "negative", r"(?:the )?camera (?:clips (?:through|into)|gets stuck (?:on|in)|blocks (?:the|your) view)\b[^,;.!?]*"),
    ("monetization", "negative", r"(?:paid|mandatory) microtransactions|(?:locked|gated) behind (?:a )?paywall|"
                                   r"(?:forced|required) to pay (?:for|to) [^,;.!?]+"),
    ("monetization", "positive", r"(?:no|without) (?:microtransactions|in[- ]game purchases|loot boxes)"),
    ("difficulty", "negative", r"(?:no|without) (?:any )?(?:save |respawn )?checkpoints|"
                                r"(?:restart|start) (?:the |an? )?(?:entire|whole) level (?:on|after|when) [^,;.!?]+"),
)
DETAIL_RULES = [(aspect, tone, re.compile(r"\b(?:" + pattern + r")\b", re.I)) for aspect, tone, pattern in DETAILS]


def aspect_cues(text: str) -> set[str]:
    return {aspect for aspect, pattern in CUES.items() if pattern.search(text)}


def trimmed(text: str, left: int, right: int) -> tuple[int, int]:
    while left < right and text[left] in " \t,;:–—":
        left += 1
    while left < right and text[right - 1] in " \t,;:–—.!?":
        right -= 1
    return left, right


def specific(text: str) -> bool:
    size = len(re.findall(r"\b\w+\b", text))
    return ((2 <= size <= 38 or SHORT_CAUSE.fullmatch(text) is not None) and not GENERIC.fullmatch(text)
            and not HEDGE.search(text[:25]))


def explicit_links(text: str, left: int, right: int) -> list[ReasonSpan]:
    spans = []
    connectors = list(CONNECTOR.finditer(text, left, right))
    for index, marker in enumerate(connectors):
        end = connectors[index + 1].start() if index + 1 < len(connectors) else right
        effect_start, effect_end = trimmed(text, left, connectors[0].start())
        if not text[effect_start:effect_end] and index == 0:
            comma = text.find(",", marker.end(), end)
            if comma == -1:
                continue
            start, end = trimmed(text, marker.end(), comma)
            effect_start, effect_end = trimmed(text, comma + 1, right)
        else:
            part = re.sub(r"\s+(?:and|or)\s*$", "", text[marker.end():end], flags=re.I)
            start, end = trimmed(text, marker.end(), marker.end() + len(part))
        if (EVALUATION.search(text[effect_start:effect_end]) and specific(text[start:end])
                and not HEDGE.search(text[left:marker.start()])):
            spans.append(ReasonSpan(start, end, effect_start, effect_end, "causal_connector"))
    if spans:
        return spans

    for marker in RESULT.finditer(text, left, right):
        start, end = trimmed(text, left, marker.start())
        effect_start, effect_end = trimmed(text, marker.end(), right)
        evaluation = EVALUATION.search(text[effect_start:effect_end])
        if (specific(text[start:end]) and evaluation and evaluation.start() < 65
                and not HEDGE.search(text[start:end])):
            spans.append(ReasonSpan(start, end, effect_start, effect_end, "explicit_consequence"))
    if spans or connectors:
        return spans

    predicates = sorted([*MAKE_EFFECT.finditer(text, left, right), *CHANGE_EFFECT.finditer(text, left, right)],
                        key=lambda match: match.start())
    for verb in predicates:
        start, end = trimmed(text, left, verb.start())
        subject = re.sub(r"\s+(?:that|which)$", "", text[start:end], flags=re.I)
        end = start + len(subject)
        comma = text.find(",", verb.end(), right)
        effect_start, effect_end = trimmed(text, verb.start(), comma if comma != -1 else right)
        if (specific(subject) and len(subject.split()) <= 23 and not VAGUE_SUBJECT.search(subject)
                and not HEDGE.search(subject) and not NEGATION.search(subject + " ")):
            spans.append(ReasonSpan(start, end, effect_start, effect_end, "causal_predicate"))
            break
    return spans


def reason_spans(text: str) -> list[ReasonSpan]:
    spans = []
    left = 0
    for boundary in BOUNDARY.finditer(text):
        spans.extend(explicit_links(text, left, boundary.start()))
        left = boundary.end()
    spans.extend(explicit_links(text, left, len(text)))
    for aspect, sentiment, pattern in DETAIL_RULES:
        for match in pattern.finditer(text):
            if any(link.start <= match.start() < link.end for link in spans):
                continue
            if sentiment == "negative" and NEGATION.search(text[max(0, match.start() - 28):match.start()]):
                continue
            start, end = trimmed(text, *match.span())
            spans.append(ReasonSpan(start, end, start, end, "stated_detail", aspect, sentiment))
    return sorted(spans, key=lambda span: (span.start, span.end, span.method))
