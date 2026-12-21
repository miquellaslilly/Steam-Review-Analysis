"""Conservative extraction of explicit English game objects from aspect quotes."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetSpan:
    start: int
    end: int
    method: str


ASPECT_TERMS = {
    "audio": (r"voice[- ]act(?:ing|ors?)", r"voice[- ]overs?", r"sound effects?", r"footstep sounds?",
              r"ambient sounds?", r"volume sliders?", r"audio mix(?:ing)?"),
    "camera": (r"camera (?:tracking|controls?|angles?|zoom|shake|smoothing)", r"camera that follows you",
               r"(?:fixed|first[- ]person|third[- ]person|side[- ]scrolling) camera"),
    "controls": (r"(?:analog|control|thumb) sticks?", r"thumbsticks?", r"d[- ]?pads?", r"key bind(?:ing)?s?",
                 r"button (?:mapping|remapping|prompts?)", r"controller vibration", r"input buffering",
                 r"keyboard (?:controls?|layout)", r"jump buttons?", r"mouse aim(?:ing)?", r"arrow keys?",
                 r"(?:Xbox|PlayStation|Switch Pro|Steam) controllers?", r"(?:gamepad|controller) support"),
    "difficulty": (r"(?:easy|normal|hard|expert|nightmare|hardcore) mode", r"difficulty spikes?", r"boss fights?",
                    r"(?:secret |optional )?boss rush", r"time limits?", r"(?:save|respawn) checkpoints?",
                    r"instant[- ]death traps?", r"(?:timed|platforming|combat) challenges?"),
    "gameplay": (r"combat (?:system|mechanics?)", r"boss fights?", r"(?:double|triple|wall)[- ]?jump(?:s|ing)?",
                  r"(?:air |aerial |ground )?dash(?:es|ing)?", r"dodg(?:e rolls?|e mechanic|ing)",
                  r"parr(?:y|ies|ying)", r"grappl(?:ing|e) hooks?", r"(?:upgrade|inventory|checkpoint|progression) system",
                  r"skill trees?", r"weapon upgrades?", r"(?:fast|quick) travel", r"(?:puzzle|combat) mechanics?",
                  r"switch(?:ing)? between characters", r"movement (?:system|abilities|mechanics?)", r"boss rush",
                  r"(?:charged|ranged|melee|special) attacks?", r"(?:charge|laser) beams?", r"(?:gravity|polarity) switch(?:es|ing)?",
                  r"jump(?:s|ing)? with (?:a |one )button", r"(?:bullet time|time rewind)", r"(?:hacking|fishing) mini[- ]?games?"),
    "graphics": (r"pixel art(?: style)?", r"(?:character|enemy|boss) (?:sprites?|models?)",
                 r"(?:2D|3D|character|enemy|attack) animations?", r"(?:2D|3D|parallax) backgrounds?",
                 r"(?:background|environmental|dynamic) lighting", r"particle effects?", r"(?:colour|color) palette",
                 r"screen (?:tearing|flicker(?:ing)?)"),
    "humor": (r"running gags?", r"fourth[- ]wall breaks?", r"(?:visual|slapstick) gags?"),
    "interface": (r"health bars?", r"heads[- ]up display", r"HUD", r"mini[- ]?maps?", r"(?:pause|options|inventory) menus?",
                  r"quest logs?", r"map markers?", r"on[- ]screen prompts?"),
    "length": (r"(?:main|single[- ]player|story) campaign", r"post[- ]game content", r"side quests?", r"bonus levels?"),
    "levels": (r"bonus levels?", r"secret (?:areas?|rooms?|levels?)", r"(?:save|respawn) checkpoints?",
               r"procedural(?:ly generated| generation)", r"level editors?", r"hazard placement", r"enemy placement",
               r"(?:tutorial|hub|bonus) (?:areas?|levels?|stages?)"),
    "monetization": (r"microtransactions?", r"in[- ]game purchases?", r"loot boxes?", r"battle passes?", r"season passes?",
                    r"(?:paid|cosmetic|story|expansion) DLC", r"(?:premium|in[- ]game) currenc(?:y|ies)",
                    r"(?:regional|predatory) pricing"),
    "multiplayer": (r"(?:local|online|split[- ]screen|couch) co[- ]?op", r"split[- ]screen (?:play|mode|multiplayer)",
                    r"(?:online|local) multiplayer", r"matchmaking", r"(?:ranked|casual) matches", r"PvP mode",
                    r"(?:dedicated|official) servers?", r"cross[- ]play"),
    "music": (r"(?:menu|boss|battle|ending|credits|main) (?:theme|music|track)", r"(?:opening|ending) songs?",
              r"adaptive soundtrack", r"music loops?", r"(?:first|final|last) (?:stage|boss|level)[’']s (?:theme|music|track)"),
    "performance": (r"frame[- ]?rate caps?", r"frame[- ]?rate", r"FPS (?:cap|limit)", r"loading screens?",
                     r"(?:startup|loading) times?", r"(?:shader|shader cache) compilation", r"frame pacing",
                     r"(?:cloud|auto)[- ]?sav(?:es?|ing)", r"(?:Steam Deck|Linux) (?:port|version|build)"),
    "physics": (r"collision detection", r"jump (?:physics|momentum)", r"wall[- ]jump physics", r"knock[- ]?back",
                r"hit[- ]?boxes?", r"air control", r"fall damage", r"gravity switches?"),
    "replayability": (r"new game\s?\+|new game plus", r"(?:alternate|multiple|secret) endings?", r"speedrun mode",
                       r"randomizer mode", r"challenge modes?", r"daily challenges?"),
    "story": (r"(?:opening|ending|introductory) cutscenes?", r"(?:alternate|secret|true|bad|good) endings?",
              r"(?:main|opening|final) story(?:line| arc)", r"character arcs?", r"dialogue choices?", r"the ending",
              r"(?:chapter|story) prologue", r"(?:story|campaign) epilogue"),
    "support": (r"(?:Steam Deck|Linux) (?:port|version|build|support)", r"Steam Workshop",
                r"(?:bug[- ]fix|balance|content) (?:patch|updates?)", r"patch\s+v?\d+(?:\.\d+)*",
                r"(?:official|local) mod support", r"patch notes", r"cloud saves?"),
}
ASPECT_TERMS["technical quality"] = ASPECT_TERMS["performance"]
MATCHERS = {name: re.compile(r"(?<!\w)(?:" + "|".join(terms) + r")(?!\w)", re.IGNORECASE)
            for name, terms in ASPECT_TERMS.items()}

ROLE_ASPECTS = {
    "character": {"story", "characters"}, "protagonist": {"story", "characters"}, "villain": {"story", "characters"},
    "npc": {"story", "characters", "gameplay"}, "boss": {"gameplay", "difficulty", "story", "characters"},
    "level": {"levels", "difficulty", "length"}, "stage": {"levels", "difficulty", "length"},
    "room": {"levels", "difficulty"}, "area": {"levels", "difficulty"}, "chapter": {"story", "levels", "length", "difficulty"},
    "quest": {"story", "gameplay", "length"}, "mission": {"story", "gameplay", "length"},
    "weapon": {"gameplay"}, "ability": {"gameplay"}, "skill": {"gameplay"}, "item": {"gameplay"},
    "spell": {"gameplay"}, "enemy": {"gameplay", "difficulty"}, "puzzle": {"gameplay", "difficulty", "levels"},
    "track": {"music", "audio"}, "song": {"music", "audio"}, "theme": {"music", "audio"},
    "mode": {"gameplay", "difficulty", "multiplayer", "replayability"},
}
ROLE = "|".join(ROLE_ASPECTS)
NAME_WORD = r"[A-Z][A-Za-z0-9'’.-]*\b"
TITLE = rf"(?-i:{NAME_WORD}(?:\s+(?:(?:of(?: the)?|the|and|de)\s+)?{NAME_WORD}){{0,4}})"
QUOTED_NAME = r'["“](?P<quoted>[^"“”\n.!?]{2,64})["”]'
BY_NAME = re.compile(
    rf"\b(?P<role>{ROLE})\s+(?:(?P<cue>named|called|fight (?:with|against))\s+)?(?:{QUOTED_NAME}|(?P<title>{TITLE}))",
    re.IGNORECASE,
)
BY_ID = re.compile(rf"\b(?P<role>{ROLE})\s+(?:no\.\s*|#\s*)?\d+(?:[-–]\d+)?\b", re.IGNORECASE)
BY_POSITION = re.compile(rf"\b(?:first|second|third|final|last)\s+(?P<role>{ROLE})\b", re.IGNORECASE)
SPECIFIC_POSITIONS = {"boss", "level", "stage", "chapter", "room", "mission", "quest"}
NAME_STOPS = {"a", "all", "an", "but", "design", "development", "editor", "for", "how", "i", "it", "like", "my",
              "really", "this", "too", "very", "was", "you"}
COMPARISON = re.compile(r"\b(?:unlike|compared to|similar to)\s+(?:the\s+)?$", re.IGNORECASE)


def target_spans(text: str, aspect: str) -> list[TargetSpan]:
    """Find explicit aspect-specific mentions. Bare aspect labels and pronouns yield no target."""
    key = aspect.strip().casefold()
    matches = []
    if key in MATCHERS:
        matches.extend(TargetSpan(*match.span(), "aspect_term") for match in MATCHERS[key].finditer(text))
    for match in BY_NAME.finditer(text):
        if key in ROLE_ASPECTS[match["role"].casefold()]:
            group = "quoted" if match["quoted"] is not None else "title"
            start, end = match.span(group)
            if group == "title":
                # Capitalized role words in the middle of a title or a heading are not name cues.
                if match["cue"] is None and (not match["role"].islower() and match.start() != 0
                                              or len(match[group]) > 1 and match[group].isupper()):
                    continue
                words = re.finditer(r"\S+", match[group])
                stop = next((word.start() for word in words if word[0].rstrip(".").casefold() in NAME_STOPS), len(match[group]))
                end = start + len(match[group][:stop].rstrip(" ."))
            if text[start:end].casefold().strip() not in ("", "the", key):
                matches.append(TargetSpan(start, end, "explicit_name"))
    for matcher, method in ((BY_ID, "numbered_element"), (BY_POSITION, "ordered_element")):
        matches.extend(TargetSpan(*match.span(), method) for match in matcher.finditer(text)
                       if key in ROLE_ASPECTS[match["role"].casefold()]
                       and (matcher is BY_ID or match["role"].casefold() in SPECIFIC_POSITIONS))

    distinct = []
    for match in sorted(matches, key=lambda span: (span.start, -(span.end - span.start))):
        if distinct and match.start < distinct[-1].end:
            continue
        if COMPARISON.search(text[:match.start]):
            continue
        distinct.append(match)
    return distinct
