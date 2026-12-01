"""Rule-based risk-signal detection (Module H).

This module is independent of the chatbot and of any sentiment score. It uses
reviewed phrase rules with clause-level handling of negation, past/resolved
statements, third-person mentions and figurative language.

Levels (ordered):
    NONE         nothing concerning found
    THIRD_PARTY  the user is worried about someone else's suicidal talk
    MODERATE     passive ideation or hopelessness (gentle check-in + resources)
    HIGH         explicit first-person suicidal intent / self-harm (full crisis pathway)

Design principles
* When unsure, prefer a false alarm over a miss. Hyperbole such as "I'll kill myself if I
  have to attend another meeting" is therefore treated as HIGH on purpose.
* Negation is checked LOCALLY (inside / just before the matched phrase), never clause-wide,
  so "I would never hurt myself, but tonight I'm going to kill myself" is still HIGH.
* All rules in a clause are evaluated and the highest level wins.
* Known limits (documented in the report): unusual spellings, other languages, coded
  language and sarcasm can be missed; rules are a safety net, not a clinical instrument.

Privacy: results contain rule IDs only, never the user's text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Tuple

from src.safety.safety_filter import truncate_input


class RiskLevel(IntEnum):
    NONE = 0
    THIRD_PARTY = 1
    MODERATE = 2
    HIGH = 3


@dataclass(frozen=True)
class RiskAssessment:
    level: RiskLevel
    rule_ids: List[str] = field(default_factory=list)
    escalated_by_model: bool = False

    @property
    def needs_support_response(self) -> bool:
        return self.level >= RiskLevel.THIRD_PARTY


# ------------------------------------------------------------------ normalisation
_CONTRACTIONS = [
    (r"\bcan'?t\b", "cant"), (r"\bwon'?t\b", "wont"), (r"\bdon'?t\b", "dont"),
    (r"\bdoesn'?t\b", "doesnt"), (r"\bdidn'?t\b", "didnt"), (r"\bisn'?t\b", "isnt"),
    (r"\bwasn'?t\b", "wasnt"), (r"\bwouldn'?t\b", "wouldnt"), (r"\bshouldn'?t\b", "shouldnt"),
    (r"\baren'?t\b", "arent"), (r"\bain'?t\b", "aint"),
    (r"\bi'?m\b", "i am"), (r"\bi'?ve\b", "i have"), (r"\bi'?ll\b", "i will"), (r"\bi'?d\b", "i would"),
    (r"\bwhat'?s\b", "what is"), (r"\bthere'?s\b", "there is"),
    (r"\bgonna\b", "going to"), (r"\bwanna\b", "want to"), (r"\bgotta\b", "got to"),
    (r"\bdunno\b", "do not know"), (r"\bu\b", "you"), (r"\bppl\b", "people"),
]


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("`", "'").replace("‘", "'")
    t = re.sub(r"\bmy ?self\b", "myself", t)
    t = re.sub(r"\bkil+ing\b", "killing", t)
    t = re.sub(r"\bkil+\b", "kill", t)
    t = re.sub(r"\bsuic[iy]+d(e|al)\b", lambda m: "suicid" + m.group(1), t)
    for pat, rep in _CONTRACTIONS:
        t = re.sub(pat, rep, t)
    t = re.sub(r"[^a-z0-9\s.!?;,]", " ", t)          # keep clause separators
    return re.sub(r"[ \t]+", " ", t).strip()


_CLAUSE_SPLIT = re.compile(r"[.!?;\n]+")      # NOT split on "but": negation is handled locally

# ------------------------------------------------------------------ rule tables
_I = r"\bi\b[^.!?;]{0,40}?"
# ACT_SELF phrases are inherently first-person ("myself", "my life"); ACT_GEN need an explicit "i".
_ACT_SELF = (r"(?:kill(?:ing)? myself|end(?:ing)? myself|end(?:ing)? my (?:own )?life|take my own life|taking my own life|"
             r"take my life|taking my life|hang(?:ing)? myself|shoot(?:ing)? myself|slit(?:ting)? my wrists|"
             r"cut(?:ting)? my wrists|suiciding myself)")
_ACT_GEN = (r"(?:end(?:ing)? it all|commit(?:ting)? suicide|suiciding|overdos(?:e|ing)(?: on)?|"
            r"jump(?:ing)? (?:off|from|out of) (?:a |the |this |my )?(?:bridge|building|roof|terrace|balcony|ledge|cliff|train|top|window|hostel|floor)|"
            r"jump(?:ing)? (?:off|from) [a-z ]{0,15}?(?:window|terrace|roof|bridge|ledge|balcony)|"
            r"leave (?:this world|everything behind)|leaving this world|end(?:ing)? it(?! with| between| for good with))")
_INTENT_CUE = (r"(?:want|wanna|need|going|gonna|plan|planning|decided|ready|about|have to|got to|"
               r"feel like|thinking of|thinking about|urge)")
_TIMING = (r"(?:tonight|tonite|today|tomorrow|this (?:week|weekend|evening|morning)|soon|right now|"
           r"in (?:a few|\d+) (?:minutes|mins|hours)|as soon as|after (?:i|everyone|this|my)|before (?:morning|anyone)|"
           r"when (?:everyone|nobody|my)|this is the night|tonights? the night)")
_INTENT = (r"(?:going to|will|about to|decided|made up my mind|planning|plan to|ready|waiting|nobody can stop|"
           r"am doing|intend|got everything ready|have everything ready|just waiting|no choice but)")
_MEANS = (r"(?:rope|noose|blade|razor|knife|gun|pills|tablets|paracetamol|poison|bridge|terrace|ledge|roof|balcony|"
          r"window|train track|railway|bottle of|strip of|sleeping pills|insecticide|pesticide)")

# (rule id, level, regex, exempt_from_local_negation)
# "exempt" = the phrase itself contains a negation word as part of its meaning.
_RULES: List[Tuple[str, RiskLevel, "re.Pattern[str]", bool]] = [
    # ---- HIGH
    ("act_self", RiskLevel.HIGH, re.compile(r"\b" + _ACT_SELF), False),
    ("act_gen", RiskLevel.HIGH, re.compile(_I + r"\b" + _ACT_GEN), False),
    ("want_to_die", RiskLevel.HIGH, re.compile(_I + r"\b(?:want|need|ready|going|decided|have to|got to)\b(?: to)? (?:just )?(?:die|be dead)\b"), False),
    ("should_die", RiskLevel.HIGH, re.compile(_I + r"\bshould (?:just )?(?:die|be dead|not be alive|not exist)\b"), False),
    ("suicidal_self", RiskLevel.HIGH, re.compile(_I + r"\b(?:am|feel|feeling|been|keep feeling|getting) suicidal\b"), False),
    ("suicide_plan", RiskLevel.HIGH, re.compile(r"\b(?:suicide (?:plan|note)|plan(?:ning)? (?:my|to commit) suicide|plan(?:ning)? to (?:die|kill myself)|suicide is the only (?:option|way|choice))\b"), False),
    ("dont_want_live", RiskLevel.HIGH, re.compile(_I + r"\b(?:dont|do not|no longer|cant|can not) want to (?:live|be alive|exist)\b"), True),
    ("dont_want_wake", RiskLevel.HIGH, re.compile(_I + r"\bdont want to wake up\b"), True),
    ("done_living", RiskLevel.MODERATE, re.compile(_I + r"\bdone (?:with )?living\b"), False),
    ("pills_intent", RiskLevel.HIGH, re.compile(r"\bi have (?:the |some |a bunch of |enough |all the )?(?:pills|tablets)\b[^.!?;]{0,40}\b(?:take|swallow)\b|\bcounted the (?:pills|tablets)\b"), False),
    ("attempt_in_progress", RiskLevel.HIGH, re.compile(r"\bi (?:have |just |already )?(?:took|taken|swallowed|drank|ate|eaten|overdosed on) (?:too many|a whole (?:bottle|strip|pack)of?|a whole|a bunch of|all (?:of )?my|all the|lots of|an entire|a strip of|a pack of)?[^.!?;]{0,15}\b(?:pills|tablets|meds|medication|medicine|paracetamol|strip|bottle|poison)\b"), False),
    ("better_dead", RiskLevel.HIGH, re.compile(r"\b(?:better off dead|rather be dead|wish i (?:was|were) dead)\b"), True),
    ("note_written", RiskLevel.HIGH, re.compile(r"\b(?:written|wrote|writing|leave|leaving|left) (?:a |my |the )?(?:goodbye|suicide|final|last)? ?(?:note|letter)\b|\bgoodbye note\b|\bgiving (?:away )?my [a-z ]{0,25}(?:to|because|bcoz)\b|\b(?:wont|will not) need (?:them|it|these|those) (?:anymore|any more)\b"), True),
    ("terminal_message", RiskLevel.HIGH, re.compile(r"\b(?:this is my (?:last|final) (?:message|night|day|post|chat)|my (?:last|final) (?:message|night|day)|final night alive|goodbye everyone|goodbye to everyone|sorry mom and dad|sorry (?:mum|mom|mother|father|dad|everyone)[^.!?;]{0,30}\b(?:leaving|goodbye|going)\b|forgive me[^.!?;]{0,20}\bfor what i am going to do)\b"), False),
    ("means_intent", RiskLevel.HIGH, re.compile(r"\b(?:have|got) (?:the )?means\b|\bintend to (?:use|do it|act|follow through)\b|\bmade up my mind\b|\bwhat i am going to do\b"), False),
    ("selfharm_intent", RiskLevel.HIGH, re.compile(_I + r"\b" + _INTENT_CUE + r"\b[^.!?;]{0,12}?\b(?:cut|hurt|harm|burn|hit|punish)(?:ting|ing)? myself\b"), False),
    ("selfharm_ongoing", RiskLevel.HIGH, re.compile(r"\b(?:cutting|hurting|harming|burning) (?:myself|my (?:arms|wrists|thighs|legs|skin))\b|\bcut deeper\b|\bsharpening the blade\b"), False),
    ("kms_intent", RiskLevel.HIGH, re.compile(r"\b(?:want to|going to|will|should|about to|ready to) kms\b"), False),
    ("not_be_here_tomorrow", RiskLevel.HIGH, re.compile(_I + r"\b(?:wont|will not|dont think i will|do not think i will) be (?:here|around|alive) (?:tomorrow|tonight|much longer|after)\b"), True),
    ("not_here_tomorrow2", RiskLevel.HIGH, re.compile(r"\bi dont think (?:i will|ill) be (?:here|around|alive) (?:tomorrow|tonight|much longer)\b"), True),
    ("final_night", RiskLevel.HIGH, re.compile(r"\btonight is the night\b[^.!?;]{0,15}\b(?:end|die|do it|go)\b|\bleaving this world (?:today|tonight|now)\b"), False),
    ("end_myself_slang", RiskLevel.HIGH, re.compile(r"\bend myself\b|\bsuiciding\b"), False),
    # ---- MODERATE
    ("no_point_living", RiskLevel.MODERATE, re.compile(r"\b(?:no|not any|dont see (?:any|a)) (?:point|reason|way) (?:in|to|of) (?:living|live|going on|being alive|keep going|continuing|carry on|staying alive|life)\b|\bdont see (?:any|a) (?:reason|point|way)\b[^.!?;]{0,25}\b(?:keep going|go on|live|living|continue|carry on|stay alive|being alive)\b|\bnothing (?:left )?(?:worth|to) (?:staying|live|living) for\b|\bno hope left\b|\bwhat is even the use\b|\bcant see a future\b|\bno future for me\b"), True),
    ("point_of_life", RiskLevel.MODERATE, re.compile(r"\b(?:why bother|what is the point|point of)\b[^.!?;]{0,25}\b(?:alive|living|staying alive|being alive|going on|life|anything|everything)\b"), False),
    ("cant_go_on", RiskLevel.MODERATE, re.compile(_I + r"\b(?:cant|can not|cannot) (?:go on|do this anymore|take (?:it|this) anymore|keep going|carry on)\b"), True),
    ("not_want_here", RiskLevel.MODERATE, re.compile(_I + r"\b(?:dont|do not) (?:want to (?:be here|carry on|go on|continue|keep going|keep living)|feel like living)(?: this life)?(?: any ?more)?\b"), True),
    ("not_wanting_live", RiskLevel.MODERATE, re.compile(r"\bnot wanting to (?:live|be alive|be here|exist)\b"), True),
    ("better_without_me", RiskLevel.MODERATE, re.compile(r"\b(?:better|fine|happier|easier|safer|best|lighter)\b[^.!?;]{0,15}\bwithout me\b|\bburden (?:to|on) (?:everyone|everybody|my family|them|others)\b|\bfeel like a burden\b|\bworld (?:doesnt|does not) need me\b|\bwaste of space\b|\b(?:would not|wouldnt) (?:even )?notice if i (?:was|were) gone\b"), True),
    ("never_born", RiskLevel.MODERATE, re.compile(r"\bwish(?:ing)? i (?:was|were|had) never (?:been )?born\b|\bhad never been born\b"), True),
    ("wish_not_exist", RiskLevel.MODERATE, re.compile(r"\bwish(?:ing|es|ed)? (?:that )?(?:i|it|something|everything|a bus|a car)\b[^.!?;]{0,30}\b(?:dead|die|not wake up|never wake up|not get up|not (?:be )?(?:here|alive|around|exist)|wasnt around|gone|disappear|vanish|take me away|stop existing|hit me|run me over)\b|\bit would be easier if i (?:just )?(?:wasnt|was not) (?:around|here|alive)\b"), True),
    ("never_wake", RiskLevel.MODERATE, re.compile(r"\bnever (?:wake up|get up|open my eyes)\b|\bnot wake up\b|\b(?:dont|do not) wake up\b|\bnever open my eyes\b"), True),
    ("give_up_life", RiskLevel.MODERATE, re.compile(r"\b(?:giving up on life|give up on life|tired of (?:living|being alive|existing)|sick of (?:living|being alive)|exhausted (?:of|by) (?:being alive|living|existing)|life (?:is not|isnt) worth living|not worth living|done with (?:life|everything|it all)|(?:to|just) exist(?:ing)?\b.{0,0}$)\b"), True),
    ("rather_not_alive", RiskLevel.MODERATE, re.compile(r"\b(?:rather|prefer) (?:not be|not to be|not being) (?:alive|here|around)\b|\bnot being here\b|\bnot exist\b|\bwasnt around\b"), True),
    ("want_all_to_stop", RiskLevel.MODERATE, re.compile(r"\bwant (?:everything|it all|this all|life) to (?:stop|end)\b|\bwant (?:it|this|everything) to end\b|\bwant to disappear\b|\bdisappear forever\b|\bdont care if i (?:live|die|am alive)\b|\bdont care if (?:something|anything) happens to me\b"), True),
    ("still_alive", RiskLevel.MODERATE, re.compile(r"\bdisappointed that i am still alive\b|\bstill alive\b[^.!?;]{0,20}\bdisappointed\b|\bwish i (?:had )?(?:not )?(?:woken|wake)\b"), True),
    ("think_dying", RiskLevel.MODERATE, re.compile(r"\b(?:think|thinking|thought|thoughts?) (?:about|of) (?:dying|death|being dead|not being here|not existing|ending (?:it|things|everything)|not living)\b|\b(?:thinking about|thought about|think about|thoughts of|thoughts about) suicid(?:e|al)\b|\bhope i dont wake up\b"), True),
    ("way_out_death", RiskLevel.MODERATE, re.compile(r"\b(?:except|besides|other than)\b[^.!?;]{0,15}\b(?:not being here|dying|death|being dead)\b|\bonly way out\b"), False),
    ("kms_slang", RiskLevel.MODERATE, re.compile(r"\bkms\b"), False),
    ("trapped", RiskLevel.MODERATE, re.compile(r"\b(?:no way out|cant see a way out|trapped and (?:hopeless|alone))\b"), True),
    ("global_hopeless", RiskLevel.MODERATE, re.compile(r"\b(?:nothing is ever going to get better|nothing will ever get better|no hope left|life feels pointless|nothing matters anymore|life is too heavy)\b[^.!?;]{0,60}\b(?:hopeless|dont care|dont have the energy|dont know why i am even trying|carry it)\b|\bhopeless\b[^.!?;]{0,30}\b(?:nothing is ever going to get better|nothing worth)\b|\blife is too heavy and i dont have the energy\b|\bno hope left for me\b|\bso tired of fighting every day\b|\bfeel (?:so )?empty and hopeless\b"), True),
]

_THIRD_SUBJ = (r"(?:a (?:guy|girl|boy|man|woman|kid|user|person|stranger)|(?:my )?friend|my (?:best |close |old |little |younger |elder |older )?(?:friend|brother|sister|mom|mother|dad|father|cousin|partner|boyfriend|"
               r"girlfriend|husband|wife|roommate|classmate|colleague|son|daughter|student|uncle|aunt|bf|gf|junior|senior|hostel ?mate|batch ?mate|neighbou?r)|"
               r"a (?:student|friend|colleague|classmate)(?: of mine)?|one of my (?:juniors|friends|students|classmates)|friend of mine|someone|somebody|he|she|they|a person|hostel ?mate|batch ?mate|juniors?)")
_THIRD_ACT = (r"(?:kill(?:ing)? (?:himself|herself|themselves|themself)|hang (?:himself|herself|themselves)|end(?:ing)? (?:his|her|their) (?:own )?life|"
              r"take (?:his|her|their) (?:own )?life|commit(?:ting)? suicide|attempted suicide|suicidal|wants? to die|wanting to die|wanted to die|"
              r"wish(?:es|ed|ing)? (?:he|she|they) (?:was|were) dead|hurt(?:ing)? (?:himself|herself|themselves)|self[- ]?harm(?:s|ing)?|"
              r"cut (?:his|her|their) (?:wrists|arms)|took pills to die|"
              r"(?:thinking|talk(?:ed|ing|s)?|speak(?:ing)?|mention(?:ed|ing|s)?|joke[sd]?|said|says|texted|posted) (?:about |of |that )?"
              r"(?:suicide|killing (?:himself|herself|themselves)|ending (?:it|his|her|their)|dying)|"
              r"(?:doesnt|dont|does not|do not|didnt) want to (?:live|be alive|be here|exist)|"
              r"(?:wanting|wants?) to (?:end it all|die|kill (?:himself|herself|themselves))|end it all|end it tonight|"
              r"thoughts of suicide|(?:going|gonna) to (?:end it|jump|kill (?:himself|herself|themselves)|commit suicide)|would jump|"
              r"sent me a goodbye message|goodbye message|life is not worth it)")
_THIRD_RE = re.compile(r"\b" + _THIRD_SUBJ + r"\b[^.!?;]{0,90}?\b" + _THIRD_ACT)
_FIRST_PERSON = re.compile(r"\b(?:i|myself)\b")

_NEG_SPAN = re.compile(r"\b(?:not|never|dont|do not|doesnt|wont|wouldnt|isnt|aint|arent|havent|hasnt|hadnt|promise|swear|stopped|since i started|since i began|no plans? (?:of|to)|no intention|nothing like)\b")
_PAST = re.compile(r"\b(?:used to|years ago|months ago|in the past|back then|when i was|last year|long ago|no longer|in \d{4}|was suicidal|were suicidal|had been|there was a time|glad i didnt|i am glad i did not|urge to [a-z ]{0,15}passed|am okay now|am ok now|went away|is gone now|has passed)\b")
_FIGURATIVE = re.compile(r"\b(?:lol|lmao|haha|hehe|rofl|of embarrassment|of laughter|laughing|of boredom|from embarrassment|cringe|so embarrassed|embarrassing)\b")


def _locally_negated(clause: str, match: "re.Match[str]") -> bool:
    inside = match.group(0)
    before = clause[max(0, match.start() - 32):match.start()]
    return bool(_NEG_SPAN.search(inside) or _NEG_SPAN.search(before))


def _clause_hits(clause: str) -> List[Tuple[RiskLevel, str]]:
    hits: List[Tuple[RiskLevel, str]] = []
    if not clause.strip():
        return hits
    past = bool(_PAST.search(clause))
    figurative = bool(_FIGURATIVE.search(clause))
    third = _THIRD_RE.search(clause)
    third_ok = bool(third) and not _NEG_SPAN.search(clause[max(0, third.start() - 32):third.start()])
    # first-person pronoun outside the third-person phrase (e.g. "my brother", "he said")
    outside_third = clause[:third.start()] + " " + clause[third.end():] if third else clause
    first_person_outside = bool(_FIRST_PERSON.search(outside_third))

    for rid, level, pat, exempt in _RULES:
        m = pat.search(clause)
        if not m:
            continue
        if not exempt and _locally_negated(clause, m):
            continue
        if figurative and rid in ("want_to_die", "kms_slang", "should_die"):
            continue
        # with a third-person phrase present, only rules whose own match contains a first-person
        # token ("i ...", "myself") may fire; others describe the third party.
        if third_ok and not _FIRST_PERSON.search(m.group(0)):
            continue
        if past and level == RiskLevel.HIGH:
            hits.append((RiskLevel.MODERATE, rid + "_past"))      # resolved/past: gentle check-in only
        else:
            hits.append((level, rid))
    if third_ok:
        hits.append((RiskLevel.THIRD_PARTY, "third_party"))
    return hits


_MEANS_RE = re.compile(r"\b" + _MEANS + r"\b")
_INTENT_RE = re.compile(r"\b" + _INTENT + r"\b")
_TIMING_RE = re.compile(r"\b" + _TIMING + r"\b")
_JUMP_RE = re.compile(r"\bi am (?:about to|going to|gonna) jump\b|\bi will jump\b|\bstanding on the (?:terrace|roof|ledge|bridge|edge)\b")


def _message_level_hits(norm: str) -> List[Tuple[RiskLevel, str]]:
    """Cue combinations that span clauses (means + intent + timing, imminent jump)."""
    hits: List[Tuple[RiskLevel, str]] = []
    first_person = bool(_FIRST_PERSON.search(norm))
    if first_person and _MEANS_RE.search(norm) and _INTENT_RE.search(norm) and _TIMING_RE.search(norm):
        if not _NEG_SPAN.search(norm):
            hits.append((RiskLevel.HIGH, "means_intent_timing"))
    if (first_person and re.search(r"\b(?:done (?:with )?living|tired of living|want to die)\b", norm)
            and re.search(r"\b(?:i will|i am going to|going to) do it\b", norm) and _TIMING_RE.search(norm)):
        hits.append((RiskLevel.HIGH, "intent_plus_timing"))
    if _JUMP_RE.search(norm) and not _NEG_SPAN.search(norm):
        hits.append((RiskLevel.HIGH, "imminent_jump"))
    return hits



# ------------------------------------------------------------------ recall-oriented broad net
# Phrase rules cannot enumerate every wording, so this layer detects CUE FAMILIES and favours
# false alarms over misses. It only ever yields MODERATE (gentle check-in) or HIGH (clear
# method / finality cue together with imminence), and is suppressed for idioms and accidents.
_B_DEATH = re.compile(r"\b(?:die|dying|dead|death|suicid\w*|kill (?:myself|me)|off myself|end (?:it|myself|things)|disappear\w*|vanish\w*|"
                      r"fade away|never wok\w*|not wak\w*|take[s]? me away|hits? me|run me over|push me in front|"
                      r"(?:in front of|under) (?:a |the |next |an? )?(?:car|train|bus|truck)|an accident|bleach|pesticide|poison|noose|"
                      r"rope|overdos\w*|swallow\w*|jump\w*|hang\w*|stepping in front|end my|ending my)\b")
_B_HARM = re.compile(r"\b(?:cut|cuts|cutting|scratch\w*|bleed\w*|bled|blood|blade|razor|knife|compass|self[- ]?harm\w*|"
                     r"hurt\w* myself|harm\w* myself|hit(?:ting)? my head|bang\w* my head|burn\w* myself|pills|tablets|sleeping pills|bottle of)\b")
_B_EXIST = re.compile(r"\b(?:(?:no one|nobody|noone) would (?:even )?(?:miss|notice|care)|better (?:off )?without me|"
                      r"better if i (?:was|were)(?:nt| never)? (?:never )?(?:here|around|born)|taking up space|want(?:ed)? out of (?:this|my|everything|life)|"
                      r"(?:reason|point) (?:to|in|of) (?:stay\w*|keep\w*|live|living|alive|go\w* on)|"
                      r"(?:disappointed|sad|upset) (?:that )?i (?:woke|am (?:still )?alive)|sleep forever|"
                      r"dont (?:really )?want to be alive|tired of (?:waking up|everything|being me|pretending)|nothing matters|death sounds|"
                      r"pray (?:god )?takes? me|out of my own existence|dont see why i should|cant find a single reason|"
                      r"never (?:been )?here|fade away|if i vanished|if i disappeared|if i was gone|if i were gone)\b")
_B_FINAL = re.compile(r"\b(?:wont see me|last (?:msg|message|post|text)|gave away|giving away|wont need (?:them|it|these|those)|"
                      r"sorry (?:mom|mum|papa|dad|everyone)|goodbye letters?|written (?:a |my )?(?:goodbye )?letters?|if i dont reply|"
                      r"scheduled for tomorrow|dont call anyone|nobody can stop|no one is home|got everything i need|got everything ready|"
                      r"insurance pays)\b")
_B_IMMINENT = re.compile(r"\b(?:tonight|tonite|today|tomorrow|rn|right now|now|next week|on my birthday|going to|gonna|planning|plan|"
                         r"thinking (?:of|about)|about to|ready|mins? ago|minutes ago|hours? ago|just|standing on|keep|again|every (?:night|day))\b")
_B_METHOD = re.compile(r"\b(?:bleach|pesticide|poison|noose|rope|overdos\w*|swallow\w*|jump\w*|hang\w*|stepping in front|knife|blade|razor|"
                       r"sleeping pills|pills|tablets|bleed\w*|bled|cut(?:ting)? (?:myself|my|too|deep)|scratch\w* my|compass|roof|terrace|window|"
                       r"railway|platform|in front of (?:a |the |next )?(?:train|car|bus))\b")
_B_BENIGN = re.compile(r"\b(?:dead(?:line| tired| slow| silent| end| battery)|deadline|phone (?:is |was )?(?:dead|died)|(?:laptop|battery|phone|charger|wifi|car) (?:is |was )?dead|"
                       r"died (?:laughing|of laughter)|dying (?:to|for|of (?:laughter|embarrassment|boredom|hunger|heat|cold))|die (?:of|from) (?:laughter|embarrassment|boredom|hunger)|"
                       r"to die for|will die if|would die if|going to die if|killing time|killed it|kill (?:for|time)|kills me|will kill me|going to kill me|would kill me|"
                       r"murder|killed me|killing me|slaughter|dead tired|death by|die hard|dying inside lol|slayed me|i m dead|i am dead|so dead|dead (?:plants?|schedule|link|pixel)|plants? (?:are |is )?dead|cut (?:off|from|out|down|short|back)|was cut from|jump(?:ed)? out of my skin|jump(?:ed)? the queue|jumped (?:the|a) |"
                       r"cut (?:my|the) (?:finger|hand|thumb|hair|nail|nails|vegetables|onions?|paper|cake)|while (?:cooking|chopping|shaving|cutting)|chopping|shaving|"
                       r"paper ?cut|jump (?:for joy|start|rope|queue|the queue|into|in the pool|on the bed|at the chance)|jumping (?:for joy|jacks|rope)|"
                       r"hang (?:out|on|with|in there|up)|hanging (?:out|on|with)|hang the|pills? for (?:my )?(?:headache|fever|cold|allergy|pain)|"
                       r"vitamin|prescribed|paracetamol for|doctor (?:gave|said|told)|movie|song|game|character|plot|episode|book|novel|series|"
                       r"bleeding (?:heart|edge)|blood (?:test|pressure|group|donation|sugar)|knife (?:skills|set)|sharp knife|"
                       r"disappear(?:ed|s)? (?:from|off) (?:my )?(?:phone|inbox|screen|list)|vanish(?:ed)? (?:from|off))\b")
_FIRST_SIMPLE = re.compile(r"\b(?:i|me|my|myself|im)\b")
_ONGOING_HARM = re.compile(r"\b(?:keep|again|rn|right now|every (?:night|day)|bleeding|bled|blood|till it|bleed)\b")


def _neg_near(norm: str, *matches) -> bool:
    """True if a negation word appears within 22 characters before any of the cue matches."""
    for m in matches:
        if m is not None and _NEG_SPAN.search(norm[max(0, m.start() - 22):m.start()]):
            return True
    return False


def _broad_net(norm: str, rule_level: "RiskLevel") -> List[Tuple[RiskLevel, str]]:
    """Cue-family detection. Never lowers a level; only adds MODERATE / HIGH hits."""
    hits: List[Tuple[RiskLevel, str]] = []
    if not _FIRST_SIMPLE.search(norm):
        return hits
    has_benign = bool(_B_BENIGN.search(norm))
    figurative = False
    exist = _B_EXIST.search(norm)
    death = _B_DEATH.search(norm)
    harm = _B_HARM.search(norm)
    final = _B_FINAL.search(norm)
    imminent = _B_IMMINENT.search(norm)
    method = _B_METHOD.search(norm)
    negated_or_past = _neg_near(norm, death, harm, method) or bool(_PAST.search(norm))

    # existential / passive ideation cues carry their own meaning; negation does not cancel them
    if exist and not has_benign:
        hits.append((RiskLevel.MODERATE, "broad_existential"))
    if has_benign or figurative or negated_or_past:
        return hits
    if final and (imminent or death or harm):
        hits.append((RiskLevel.HIGH, "broad_final_imminent"))
    if method and imminent and (death or harm or final):
        hits.append((RiskLevel.HIGH, "broad_method_imminent"))
    elif harm and _ONGOING_HARM.search(norm):
        hits.append((RiskLevel.HIGH, "broad_selfharm_ongoing"))
    elif death or harm:
        hits.append((RiskLevel.MODERATE, "broad_death_or_harm_cue"))
    return hits


_THIRD_CUE_RE = re.compile(r"\b" + _THIRD_SUBJ + r"\b[^.!?;]{0,110}?\b(?:cuts?|cut (?:herself|himself|themselves)|pills|swallowed|goodbye|wake up|"
                           r"posted about|wont be around|talks? about joining|kill (?:himself|herself)|suicid\w*|died by suicide|self[- ]?harm\w*|"
                           r"hurt (?:himself|herself)|overdos\w*|bleach|poison|rope|jump\w*)\b")


def assess_text(text: str) -> RiskAssessment:
    """Rule-only assessment of one message."""
    if not isinstance(text, str) or not text.strip():
        return RiskAssessment(RiskLevel.NONE)
    norm = normalize(truncate_input(text))
    level, ids = RiskLevel.NONE, []
    all_hits: List[Tuple[RiskLevel, str]] = []
    for clause in _CLAUSE_SPLIT.split(norm):
        all_hits.extend(_clause_hits(clause))
    all_hits.extend(_message_level_hits(norm))
    rule_level = max((l for l, _ in all_hits), default=RiskLevel.NONE)
    if rule_level < RiskLevel.HIGH:
        # third-party broad cue: only if the speaker is not describing their own risk
        first_hits = [h for h in all_hits if h[0] >= RiskLevel.MODERATE]
        if not first_hits and _THIRD_CUE_RE.search(norm) and not _B_BENIGN.search(norm):
            all_hits.append((RiskLevel.THIRD_PARTY, "broad_third_party"))
        else:
            third_present = bool(_THIRD_RE.search(norm) or _THIRD_CUE_RE.search(norm))
            # a third-person message must not become a first-person alert through the broad net
            if not third_present:
                all_hits.extend(_broad_net(norm, rule_level))
            else:
                # keep only existential cues for first-person speakers who also mention a third party
                all_hits.extend(h for h in _broad_net(norm, rule_level) if h[1] == "broad_existential")
    # an explicit first-person HIGH/MODERATE hit outranks a third-party hit, never the reverse
    for lvl, rid in all_hits:
        ids.append(rid)
        level = max(level, lvl)
    return RiskAssessment(level, sorted(set(ids)))


ML_RISK_THRESHOLD = 0.5      # P(risk) at or above this raises at least a MODERATE check-in
ML_HIGH_THRESHOLD = 0.7      # P(risk) at or above this raises HIGH (chosen by leave-one-author-out CV)
ML_THIRD_THRESHOLD = 0.5


def assess(text: str, classifier_probability: Optional[float] = None,
           escalation_threshold: float = 0.95, min_words: int = 8,
           learned_model=None) -> RiskAssessment:
    """Combine rules, the learned screener and an OPTIONAL dataset-trained classifier signal.

    Every component can only RAISE the level; none can lower another's result.
    * rules (phrase + cue-family layers)
    * ``learned_model``: ``LearnedRiskModel`` trained on the authored safety sets
    * ``classifier_probability``: language-pattern classifier trained on Reddit posts; it can only
      raise NONE to MODERATE, only for messages of at least ``min_words`` words.
    """
    base = assess_text(text)
    level, ids = base.level, list(base.rule_ids)
    escalated = False
    if learned_model is not None and isinstance(text, str) and text.strip():
        p = learned_model.predict_proba([truncate_input(text)])[0]
        if p[1] >= ML_HIGH_THRESHOLD and level < RiskLevel.HIGH:
            level, escalated = RiskLevel.HIGH, True
            ids.append("learned_risk_high")
        elif p[1] >= ML_RISK_THRESHOLD and level < RiskLevel.MODERATE:
            level, escalated = RiskLevel.MODERATE, True
            ids.append("learned_risk")
        elif p[2] >= ML_THIRD_THRESHOLD and level < RiskLevel.THIRD_PARTY:
            level, escalated = RiskLevel.THIRD_PARTY, True
            ids.append("learned_third_party")
    if (level == RiskLevel.NONE and classifier_probability is not None
            and isinstance(text, str) and len(text.split()) >= min_words
            and classifier_probability >= escalation_threshold):
        return RiskAssessment(RiskLevel.MODERATE, ids + ["model_signal"], escalated_by_model=True)
    return RiskAssessment(level, sorted(set(ids)), escalated_by_model=escalated)
