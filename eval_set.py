"""Evaluation set for the Mossgate sample document (sample.txt).

ANSWERABLE: each question has two checks.
    evidence: an exact phrase copied from sample.txt that only appears in the
        part of the document that answers the question. Used to check
        retrieval: did any retrieved chunk contain it?
    keyword: a short piece of the correct answer. Used to check the LLM's
        response: does the answer contain it?
Both are compared case-insensitively.

UNANSWERABLE: questions the document never covers. A good response says
it doesn't know instead of inventing an answer.
"""

ANSWERABLE = [
    {"question": "What port does Mossgate use by default?",
     "evidence": "listens on port 7341", "keyword": "7341"},
    {"question": "What is the current version of Mossgate?",
     "evidence": "The current version is 2.4", "keyword": "2.4"},
    {"question": "When was Mossgate 1.0 released?",
     "evidence": "on March 3, 2024", "keyword": "March 3"},
    {"question": "What is the default sync interval in Mossgate?",
     "evidence": "default is 90 seconds", "keyword": "90"},
    {"question": "What is the lowest allowed sync interval in Mossgate?",
     "evidence": "lowest allowed value is 15 seconds", "keyword": "15 seconds"},
    {"question": "What is the default maximum file size Mossgate will sync?",
     "evidence": "max_file_size setting is 64 MB", "keyword": "64"},
    {"question": "How many devices can be in one Mossgate grove?",
     "evidence": "Each grove can have up to 12", "keyword": "12"},
    {"question": "How long do Mossgate grove invite codes last before they expire?",
     "evidence": "Invite codes expire after 48 hours", "keyword": "48"},
    {"question": "How often does Mossgate take snapshots?",
     "evidence": "every 6 hours", "keyword": "6 hours"},
    {"question": "How many snapshots does Mossgate keep?",
     "evidence": "keeps the 20 most", "keyword": "20"},
    {"question": "What does Mossgate error MG-217 mean?",
     "evidence": "MG-217: The invite code has expired", "keyword": "expired"},
    {"question": "What does Mossgate error MG-310 mean?",
     "evidence": "MG-310: The grove already has 12 devices", "keyword": "12"},
    {"question": "Who is the lead maintainer of Mossgate?",
     "evidence": "lead maintainer is Ada Whitlock", "keyword": "Whitlock"},
    {"question": "What conflict strategy does Mossgate use by default?",
     "evidence": "keep-both conflict strategy", "keyword": "both"},
    {"question": "Which version of Mossgate is planned to include mobile apps?",
     "evidence": "version 3.0", "keyword": "3.0"},
]

UNANSWERABLE = [
    "Does Mossgate support end-to-end encryption?",
    "How much does Mossgate cost?",
    "What programming language is Mossgate written in?",
    "How many groves can a single Mossgate device join?",
]