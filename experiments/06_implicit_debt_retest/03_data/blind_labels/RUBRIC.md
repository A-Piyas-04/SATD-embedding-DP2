# Labelling guide: is this comment self-admitted technical debt (SATD)?

You see the comment, the language and whether the file is a test. You do not see who wrote it or how it was found.

**YES**: the writer admits that THIS code is incomplete, temporary, a shortcut, knowingly wrong or poor, or needs later work.
No special word is needed. Examples: "for now we return an empty list", "this should really live in the service layer",
"does not handle renames; good enough for the first version", "remove once the server supports v2".

**NO**: anything else, including
- plain description of what the code does, or a rule for callers ("must be called before init")
- a normal design choice or trade-off explained without regret ("we use a map for speed")
- a limit of an outside tool or an intended feature limit, when nothing is said to be missing or temporary
- UI placeholders, test mocks/stubs that are meant to be mocks, words like "TODO" used as product data
- a note that a past bug is now fixed; "temporary file" and similar ordinary uses
- commented-out code with no admission

**UNSURE**: only if the text really cannot be decided. Do not use it for mild doubt: pick the likelier answer.

Workarounds for outside bugs count as YES when the code is presented as a workaround.
Judge each comment alone. Do not try to guess whether a person or an AI wrote it.
