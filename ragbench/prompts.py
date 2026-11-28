"""QA prompts shared by every method so differences come from retrieval/indexing,
not from prompt wording."""
from __future__ import annotations

import re

SHORT_RULE = ("Respond with only the final answer as a short phrase (an entity, date, "
              "number, or a few words). Do not explain.")
COT_RULE = ("Think step by step in a few short sentences, then on the last line write "
            "'Answer: ' followed by the final answer as a short phrase.")

SYSTEM_CLOSED_BOOK = ("You are answering questions using only your own knowledge. "
                      "If unsure, give your best guess.")
SYSTEM_WITH_CONTEXT = ("You are answering questions using the provided context. The answer "
                       "may require combining facts from several passages.")


def qa_prompt(question: str, context: str | None, answer_format: str) -> tuple[str, str]:
    rule = COT_RULE if answer_format == "cot" else SHORT_RULE
    if context is None:
        return SYSTEM_CLOSED_BOOK + " " + rule, f"Question: {question}"
    return (SYSTEM_WITH_CONTEXT + " " + rule,
            f"Context:\n{context}\n\nQuestion: {question}")


def extract_answer(raw: str, answer_format: str) -> str:
    if answer_format == "cot":
        m = re.findall(r"answer\s*:\s*(.+)", raw, flags=re.IGNORECASE)
        # no 'Answer:' line (e.g. reasoning cut off at max_tokens): no answer, rather
        # than scoring a fragment of the reasoning
        return m[-1].strip().strip("*").strip() if m else ""
    return raw.strip().splitlines()[0].strip() if raw.strip() else ""


# RAPTOR summarization prompt (official repo wording + an explicit length target,
# instead of hard truncation via max_tokens, so thinking models aren't cut off).
RAPTOR_SUMMARY = ("Write a summary of the following, including as many key details as "
                  "possible (at most about {words} words):\n\n{context}")


# --------------------------------------------------------------------------- #
# HippoRAG (GraphRAG) prompts and parsing.
#
# These reproduce the verbatim v1 HippoRAG prompts (OSU-NLP-Group/HippoRAG,
# `legacy` branch): passage NER, post-NER OpenIE, and query NER. Upstream sends
# them as a multi-turn chat (system + a one-shot human/AI exchange + the real
# input). ragbench's LLMClient is single-turn (one system + one user string), so
# the one-shot example is folded into the user string; the system instruction and
# the example content are kept word for word.
# --------------------------------------------------------------------------- #
import json as _json

# One-shot example shared by passage NER and OpenIE (upstream `one_shot_passage`).
_HIPPO_ONESHOT_PASSAGE = (
    "Radio City\n"
    "Radio City is India's first private FM radio station and was started on 3 July 2001.\n"
    "It plays Hindi, English and regional songs.\n"
    "Radio City recently forayed into New Media in May 2008 with the launch of a music "
    "portal - PlanetRadiocity.com that offers music related news, videos, songs, and other "
    "music-related features."
)
_HIPPO_ONESHOT_PASSAGE_ENTITIES = (
    '{"named_entities":\n'
    '    ["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", '
    '"PlanetRadiocity.com"]\n'
    "}\n"
)
_HIPPO_ONESHOT_PASSAGE_TRIPLES = (
    '{"triples": [\n'
    '            ["Radio City", "located in", "India"],\n'
    '            ["Radio City", "is", "private FM radio station"],\n'
    '            ["Radio City", "started on", "3 July 2001"],\n'
    '            ["Radio City", "plays songs in", "Hindi"],\n'
    '            ["Radio City", "plays songs in", "English"]\n'
    '            ["Radio City", "forayed into", "New Media"],\n'
    '            ["Radio City", "launched", "PlanetRadiocity.com"],\n'
    '            ["PlanetRadiocity.com", "launched in", "May 2008"],\n'
    '            ["PlanetRadiocity.com", "is", "music portal"],\n'
    '            ["PlanetRadiocity.com", "offers", "news"],\n'
    '            ["PlanetRadiocity.com", "offers", "videos"],\n'
    '            ["PlanetRadiocity.com", "offers", "songs"]\n'
    "    ]\n"
    "}\n"
)

# Passage NER (upstream `ner_instruction` + one-shot + `ner_user_input`).
_HIPPO_NER_SYSTEM = ("Your task is to extract named entities from the given paragraph. \n"
                     "Respond with a JSON list of entities.\n")


def passage_ner_prompt(passage: str) -> tuple[str, str]:
    example = (f"Paragraph:\n```\n{_HIPPO_ONESHOT_PASSAGE}\n```\n\n"
               f"{_HIPPO_ONESHOT_PASSAGE_ENTITIES}")
    user = f"{example}\nNow do the same for the next paragraph.\n\nParagraph:```\n{passage}\n```"
    return _HIPPO_NER_SYSTEM, user


# Post-NER OpenIE (upstream `openie_post_ner_instruction` + one-shot + `openie_post_ner_frame`).
_HIPPO_OPENIE_SYSTEM = (
    "Your task is to construct an RDF (Resource Description Framework) graph from the given passages and named entity lists. \n"
    "Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph. \n\n"
    "Pay attention to the following requirements:\n"
    "- Each triple should contain at least one, but preferably two, of the named entities in the list for each passage.\n"
    "- Clearly resolve pronouns to their specific names to maintain clarity.\n\n"
)


def _openie_frame(passage: str, named_entity_json: str) -> str:
    return ("Convert the paragraph into a JSON dict, it has a named entity list and a triple "
            f"list.\nParagraph:\n```\n{passage}\n```\n\n{named_entity_json}\n")


def openie_prompt(passage: str, entities: list[str]) -> tuple[str, str]:
    example = (_openie_frame(_HIPPO_ONESHOT_PASSAGE, _HIPPO_ONESHOT_PASSAGE_ENTITIES)
               + _HIPPO_ONESHOT_PASSAGE_TRIPLES)
    named_entity_json = _json.dumps({"named_entities": entities})
    user = (f"{example}\nNow do the same for the next paragraph.\n\n"
            f"{_openie_frame(passage, named_entity_json)}")
    return _HIPPO_OPENIE_SYSTEM, user


# Query NER (upstream `named_entity_extraction_parallel.py` one-shot).
_HIPPO_QUERY_NER_SYSTEM = "You're a very effective entity extraction system."
_HIPPO_QUERY_NER_ONESHOT_IN = (
    "Please extract all named entities that are important for solving the questions below.\n"
    "Place the named entities in json format.\n\n"
    "Question: Which magazine was started first Arthur's Magazine or First for Women?\n\n"
)
_HIPPO_QUERY_NER_ONESHOT_OUT = '{"named_entities": ["First for Women", "Arthur\'s Magazine"]}'


def query_ner_prompt(question: str) -> tuple[str, str]:
    user = (f"{_HIPPO_QUERY_NER_ONESHOT_IN}{_HIPPO_QUERY_NER_ONESHOT_OUT}\n\n"
            f"Question: {question}\n")
    return _HIPPO_QUERY_NER_SYSTEM, user


# --------------------------------------------------------------------------- #
# Tolerant JSON parsing: strict json.loads first, then salvage the first JSON
# object/array in the text (tolerating trailing / missing commas), then [].
# --------------------------------------------------------------------------- #
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
# missing comma between two adjacent list items: "] [" -> "], [" (the one-shot
# triples example itself has a missing comma after the "English" row).
_MISSING_COMMA = re.compile(r"\]\s*\[")


def _loads_salvage(raw: str):
    if not raw or not raw.strip():
        return None
    try:
        return _json.loads(raw)
    except Exception:
        pass
    start = min([i for i in (raw.find("{"), raw.find("[")) if i != -1], default=-1)
    if start == -1:
        return None
    opener = raw[start]
    closer = "}" if opener == "{" else "]"
    end = raw.rfind(closer)
    if end <= start:
        return None
    blob = raw[start:end + 1]
    for candidate in (blob, _TRAILING_COMMA.sub(r"\1", blob)):
        for fixed in (candidate, _MISSING_COMMA.sub("], [", candidate)):
            try:
                return _json.loads(fixed)
            except Exception:
                continue
    return None


def parse_entities(raw: str) -> list[str]:
    """Parse an NER response into a list of entity strings. Returns [] on failure."""
    data = _loads_salvage(raw)
    if isinstance(data, dict):
        data = data.get("named_entities", [])
    if not isinstance(data, list):
        return []
    out, seen = [], set()
    for e in data:
        if not isinstance(e, str):
            continue
        e = e.strip()
        if e and e not in seen:
            seen.add(e)
            out.append(e)
    return out


def parse_triples(raw: str) -> list[tuple[str, str, str]]:
    """Parse an OpenIE response into (subject, relation, object) triples. [] on failure."""
    data = _loads_salvage(raw)
    if isinstance(data, dict):
        data = data.get("triples", [])
    if not isinstance(data, list):
        return []
    out = []
    for t in data:
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            continue
        if not all(isinstance(x, str) for x in t):
            continue
        s, r, o = (x.strip() for x in t)
        if s and r and o:
            out.append((s, r, o))
    return out


# --------------------------------------------------------------------------- #
# HippoRAG 2 fact filter (OSU-NLP-Group/HippoRAG, `main` branch).
#
# HippoRAG 2 retrieves candidate facts (triples) by dense similarity, then runs
# them through a DSPy-COMPILED fact filter. The prompt below is the frozen,
# already-compiled artifact from the repo (src/hipporag/prompts/
# filter_default_prompt.py's best_dspy_prompt['prog']) -- a system instruction, an
# embedded JSON schema note, and 10 few-shot demos. It is NOT fine-tuned at
# runtime; it was compiled offline by the authors (for Llama-3.3-70B) and we
# replay it verbatim on our LLMs. Upstream sends it as a multi-turn chat; ragbench
# is single-turn, so (like the v1 prompts) all demos + the real input are folded
# into ONE user string. Parsing replicates rerank.DSPyFilter.parse_filter plus the
# difflib match-back to the candidate tuples.
# --------------------------------------------------------------------------- #

_FACT_FILTER_INPUT_TMPL = (
    "[[ ## question ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n"
    "{fact_before_filter}\n\nRespond with the corresponding output fields, starting "
    "with the field `[[ ## fact_after_filter ## ]]` (must be formatted as a valid "
    "Python Fact), and then ending with the marker for `[[ ## completed ## ]]`."
)

_FACT_FILTER_OUTPUT_TMPL = (
    "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n[[ ## completed ## ]]"
)

_FACT_FILTER_SYSTEM = (
    "Your input fields are:\n"
    "1. `question` (str): Query for retrieval\n"
    "2. `fact_before_filter` (str): Candidate facts to be filtered\n\n"
    "Your output fields are:\n"
    "1. `fact_after_filter` (Fact): Filtered facts in JSON format\n\n"
    "All interactions will be structured in the following way, with the appropriate "
    "values filled in.\n\n"
    "[[ ## question ## ]]\n{question}\n\n"
    "[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\n"
    "[[ ## fact_after_filter ## ]]\n{fact_after_filter}        # note: the value you "
    "produce must be pareseable according to the following JSON schema: {\"type\": "
    "\"object\", \"properties\": {\"fact\": {\"type\": \"array\", \"description\": \"A "
    "list of facts, each fact is a list of 3 strings: [subject, predicate, object]\", "
    "\"items\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}}, \"title\": "
    "\"Fact\"}}, \"required\": [\"fact\"], \"title\": \"Fact\"}\n\n"
    "[[ ## completed ## ]]\n\n"
    "In adhering to this structure, your objective is: \n"
    "        You are a critical component of a high-stakes question-answering system "
    "used by top researchers and decision-makers worldwide. Your task is to filter "
    "facts based on their relevance to a given query, ensuring that the most crucial "
    "information is presented to these stakeholders. The query requires careful "
    "analysis and possibly multi-hop reasoning to connect different pieces of "
    "information. You must select up to 4 relevant facts from the provided candidate "
    "list that have a strong connection to the query, aiding in reasoning and "
    "providing an accurate answer. The output should be in JSON format, e.g., "
    "{\"fact\": [[\"s1\", \"p1\", \"o1\"], [\"s2\", \"p2\", \"o2\"]]}, and if no facts "
    "are relevant, return an empty list, {\"fact\": []}. The accuracy of your response "
    "is paramount, as it will directly impact the decisions made by these high-level "
    "stakeholders. You must only use facts from the candidate list and not generate "
    "new facts. The future of critical decision-making relies on your ability to "
    "accurately filter and present relevant information."
)

# The 10 verbatim few-shot demos from best_dspy_prompt['prog']['demos'].
_FACT_FILTER_DEMOS = [
    {
        "question": "Are Imperial River (Florida) and Amaradia (Dolj) both located in the same country?",
        "fact_before_filter": '{"fact": [["imperial river", "is located in", "florida"], ["imperial river", "is a river in", "united states"], ["imperial river", "may refer to", "south america"], ["amaradia", "flows through", "ro ia de amaradia"], ["imperial river", "may refer to", "united states"]]}',
        "fact_after_filter": '{"fact":[["imperial river","is located in","florida"],["imperial river","is a river in","united states"],["amaradia","flows through","ro ia de amaradia"]]}',
    },
    {
        "question": "When is the director of film The Ancestor 's birthday?",
        "fact_before_filter": '{"fact": [["jean jacques annaud", "born on", "1 october 1943"], ["tsui hark", "born on", "15 february 1950"], ["pablo trapero", "born on", "4 october 1971"], ["the ancestor", "directed by", "guido brignone"], ["benh zeitlin", "born on", "october 14  1982"]]}',
        "fact_after_filter": '{"fact":[["the ancestor","directed by","guido brignone"]]}',
    },
    {
        "question": "In what geographic region is the country where Teafuone is located?",
        "fact_before_filter": '{"fact": [["teafuaniua", "is on the", "east"], ["motuloa", "lies between", "teafuaniua"], ["motuloa", "lies between", "teafuanonu"], ["teafuone", "is", "islet"], ["teafuone", "located in", "nukufetau"]]}',
        "fact_after_filter": '{"fact":[["teafuone","is","islet"],["teafuone","located in","nukufetau"]]}',
    },
    {
        "question": "When did the director of film S.O.B. (Film) die?",
        "fact_before_filter": '{"fact": [["allan dwan", "died on", "28 december 1981"], ["s o b", "written and directed by", "blake edwards"], ["robert aldrich", "died on", "december 5  1983"], ["robert siodmak", "died on", "10 march 1973"], ["bernardo bertolucci", "died on", "26 november 2018"]]}',
        "fact_after_filter": '{"fact":[["s o b","written and directed by","blake edwards"]]}',
    },
    {
        "question": "Do both films: Gloria (1980 Film) and A New Life (Film) have the directors from the same country?",
        "fact_before_filter": '{"fact": [["sebasti n lelio watt", "received acclaim for directing", "gloria"], ["gloria", "is", "1980 american thriller crime drama film"], ["a brand new life", "is directed by", "ounie lecomte"], ["gloria", "written and directed by", "john cassavetes"], ["a new life", "directed by", "alan alda"]]}',
        "fact_after_filter": '{"fact":[["gloria","is","1980 american thriller crime drama film"],["gloria","written and directed by","john cassavetes"],["a new life","directed by","alan alda"]]}',
    },
    {
        "question": "What is the date of death of the director of film The Old Guard (1960 Film)?",
        "fact_before_filter": '{"fact": [["the old guard", "is", "1960 french comedy film"], ["gilles grangier", "directed", "the old guard"], ["the old guard", "directed by", "gilles grangier"], ["the old fritz", "directed by", "gerhard lamprecht"], ["oswald albert mitchell", "directed", "old mother riley series of films"]]}',
        "fact_after_filter": '{"fact":[["the old guard","is","1960 french comedy film"],["gilles grangier","directed","the old guard"],["the old guard","directed by","gilles grangier"]]}',
    },
    {
        "question": "When is the composer of film Aulad (1968 Film) 's birthday?",
        "fact_before_filter": '{"fact": [["aulad", "has music composed by", "chitragupta shrivastava"], ["aadmi sadak ka", "has music by", "ravi"], ["ravi shankar sharma", "composed music for", "hindi films"], ["gulzar", "was born on", "18 august 1934"], ["aulad", "is a", "1968 hindi language drama film"]]}',
        "fact_after_filter": '{"fact":[["aulad","has music composed by","chitragupta shrivastava"],["aulad","is a","1968 hindi language drama film"]]}',
    },
    {
        "question": "How many households were in the city where Angelical Tears located?",
        "fact_before_filter": '{"fact": [["dow city", "had", "219 households"], ["tucson", "had", "229 762 households"], ["atlantic city", "has", "15 504 households"], ["angelical tears", "located in", "oklahoma city"], ["atlantic city", "had", "15 848 households"]]}',
        "fact_after_filter": '{"fact": [["angelical tears", "located in", "oklahoma city"]]}',
    },
    {
        "question": "Did the movies In The Pope'S Eye and Virgin Mountain, originate from the same country?",
        "fact_before_filter": '{"fact": [["virgin mountain", "released in", "icelandic cinemas"], ["virgin mountain", "directed by", "dagur k ri"], ["virgin mountain", "icelandic title is", "f si"], ["virgin mountain", "won", "2015 nordic council film prize"], ["virgin mountain", "is a", "2015 icelandic drama film"]]}',
        "fact_after_filter": '{"fact": [["virgin mountain", "released in", "icelandic cinemas"], ["virgin mountain", "directed by", "dagur k ri"], ["virgin mountain", "icelandic title is", "f si"], ["virgin mountain", "won", "2015 nordic council film prize"], ["virgin mountain", "is a", "2015 icelandic drama film"]]}',
    },
    {
        "question": "Which film has the director who died earlier, The Virtuous Model or Bulldog Drummond'S Peril?",
        "fact_before_filter": '{"fact": [["the virtuous model", "is", "1919 american silent drama film"], ["bulldog drummond s peril", "directed by", "james p  hogan"], ["the virtuous model", "directed by", "albert capellani"], ["bulldog drummond s revenge", "directed by", "louis king"], ["bulldog drummond s peril", "is", "american film"]]}',
        "fact_after_filter": '{"fact": [["the virtuous model", "is", "1919 american silent drama film"], ["bulldog drummond s peril", "directed by", "james p  hogan"], ["the virtuous model", "directed by", "albert capellani"], ["bulldog drummond s peril", "is", "american film"]]}',
    },
]


def fact_filter_prompt(question: str, facts: list) -> tuple[str, str]:
    """Build the (system, user) fact-filter prompt. Upstream sends system + a
    multi-turn demo chat + the real input; ragbench is single-turn, so all 10 demos
    (each input template + output template) and the real input are folded into ONE
    user string joined by blank lines. `facts` is serialized exactly as upstream:
    {"fact": [[s, r, o], ...]}."""
    blocks = []
    for demo in _FACT_FILTER_DEMOS:
        blocks.append(_FACT_FILTER_INPUT_TMPL.format(
            question=demo["question"], fact_before_filter=demo["fact_before_filter"]))
        blocks.append(_FACT_FILTER_OUTPUT_TMPL.format(
            fact_after_filter=demo["fact_after_filter"]))
    fact_before_filter = _json.dumps({"fact": [list(f) for f in facts]})
    blocks.append(_FACT_FILTER_INPUT_TMPL.format(
        question=question, fact_before_filter=fact_before_filter))
    return _FACT_FILTER_SYSTEM, "\n\n".join(blocks)


_FACT_FIELD_HEADER = re.compile(r"\[\[ ## (\w+) ## \]\]")


def parse_filtered_facts(raw: str, candidates: list) -> list:
    """Replicate rerank.DSPyFilter.parse_filter + the difflib match-back. Split
    `raw` into sections on the [[ ## field ## ]] headers, take the
    `fact_after_filter` section (or the whole stripped text if no header), parse it
    (our tolerant JSON first, then a dict's "fact", then ast.literal_eval), and map
    each parsed fact back to its closest candidate tuple via difflib. Returns a
    subset of `candidates` in filter order (deduped). [] on junk/empty/no
    candidates."""
    import ast
    import difflib

    if not candidates or not raw or not raw.strip():
        return []

    # split into (field_name, value) sections like upstream parse_filter
    sections = [(None, [])]
    for line in raw.splitlines():
        m = _FACT_FIELD_HEADER.match(line.strip())
        if m:
            sections.append((m.group(1), []))
        else:
            sections[-1][1].append(line)
    sections = [(k, "\n".join(v).strip()) for k, v in sections]

    value = None
    for k, v in sections:
        if k == "fact_after_filter":
            value = v
            break
    if value is None:  # no header present: use the whole stripped text
        value = raw.strip()
    if not value:
        return []

    parsed = _loads_salvage(value)
    if isinstance(parsed, dict):
        parsed = parsed.get("fact")
    if parsed is None:
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, dict):
                parsed = parsed.get("fact")
        except Exception:
            return []
    if not isinstance(parsed, (list, tuple)):
        return []

    cand_strs = [str(list(c)) for c in candidates]
    used: set[int] = set()
    out = []
    for fact in parsed:
        if not isinstance(fact, (list, tuple)):
            continue
        key = str([str(x) for x in fact])
        match = difflib.get_close_matches(key, cand_strs, n=1, cutoff=0.0)
        if not match:
            continue
        idx = cand_strs.index(match[0])
        if idx in used:
            continue
        used.add(idx)
        out.append(candidates[idx])
    return out
