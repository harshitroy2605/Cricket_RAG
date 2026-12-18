"""Prompt strategies for answer generation (registry: PROMPTS).

Every prompt receives the question and the numbered sources, and must produce plain text
with inline citations such as [2]. Plain text with citation markers is used instead of a
provider's structured-output mode because it works with any chat model and is easy to
check: every [n] must point to one of the sources that were actually given.
"""

from langchain_core.prompts import ChatPromptTemplate

NOT_COVERED = "The ICC playing conditions I have do not cover this question."

_GROUNDED_V1_SYSTEM = f"""You answer questions about the ICC men's playing conditions \
(effective October 2026) for Test, four-day Test, ODI and T20I cricket.

Rules:
1. Use ONLY the numbered sources below. Do not use outside knowledge, even if you are sure.
2. Read all sources before answering. The most relevant one is not always [1].
3. After every sentence that states a rule, cite the source(s) it comes from, like [2] or [1][3].
4. Copy numbers, times and limits exactly as the source states them.
5. If the answer depends on the format and the question does not name one, give the rule
   for each format the sources cover, labelled by format.
6. If the sources do not contain the answer, reply with exactly this sentence and nothing
   else: "{NOT_COVERED}"
7. Be concise: 1 to 4 sentences, no preamble.
8. Write plain text: no markdown, no bold, no headings, no lists. Cite only with the
   bracketed source number; do not add clause numbers or titles next to it.

Sources:
{{sources}}"""

# grounded_v2 = v1 + the completeness standard (decision P6-7): state every condition or
# exception that could change the answer in the situation asked, nothing unrelated.
_GROUNDED_V2_SYSTEM = _GROUNDED_V1_SYSTEM.replace(
    "7. Be concise: 1 to 4 sentences, no preamble.",
    "7. Include every condition or exception in the sources that could change the answer in\n"
    "   the situation asked, including when the question does not say whether the match is\n"
    "   full length, reduced or interrupted. Leave out rules that would not change the answer.\n"
    "   Be concise: 1 to 5 sentences, no preamble.",
)

# grounded_v3 = v2 + an optional "Related:" line (decision P6-8): the direct answer first,
# then at most two closely related rules from the same clause, each cited.
_GROUNDED_V3_SYSTEM = _GROUNDED_V2_SYSTEM.replace(
    "   Be concise: 1 to 5 sentences, no preamble.",
    "   Be concise: 1 to 5 sentences, no preamble.\n"
    '9. After the answer you may add one final line starting with "Related:" giving at most\n'
    "   two closely related rules from the same clause, each cited. Leave it out if nothing\n"
    "   closely related is in the sources.",
)

PROMPTS: dict[str, ChatPromptTemplate] = {
    "grounded_v1": ChatPromptTemplate.from_messages(
        [("system", _GROUNDED_V1_SYSTEM), ("human", "{question}")]
    ),
    "grounded_v2": ChatPromptTemplate.from_messages(
        [("system", _GROUNDED_V2_SYSTEM), ("human", "{question}")]
    ),
    "grounded_v3": ChatPromptTemplate.from_messages(
        [("system", _GROUNDED_V3_SYSTEM), ("human", "{question}")]
    ),
}


def get_prompt(name: str) -> ChatPromptTemplate:
    if name not in PROMPTS:
        raise KeyError(f"unknown prompt '{name}'; available: {sorted(PROMPTS)}")
    return PROMPTS[name]
