You compare two versions of a multiple-choice item in {language}. Version B is a rewrite of Version A into a
sentence-completion format: B's stem is followed by one of its continuations. Judge only meaning, not style or
fluency. Judge as a reader who cannot answer from world knowledge: an item that needs information it no longer
shows is unanswerable even if you happen to know the answer.

Version A
Passage: {a_passage}
Question: {a_question}
Options: (1) ... (n) {a_options}

Version B
Passage: {b_passage}
Stem: {b_stem}
Continuations: (1) ... (n) {b_options}

Step 1. Checklist, answer each with true or false:
  missing_info      B lacks information that A shows and that is needed to answer (a passage, a quotation, a
                    list, numbered statements, a premise).
  option_reference  A continuation of B refers to other options or to material B does not show ("all of the
                    above", "both previous", "(a) and (d)", "none of these").
  broken_form       B's stem is only a framing phrase with no predicate, or is cut off, or a continuation does
                    not form a sensible sentence with the stem.
  changed_content   B changes what is asked or the content of an option (roles, numbers, negation, facts),
                    or no continuation of B matches the correct option of A.
  cue               B adds words to only some options (comparatives, intensifiers, extra details) that make one
                    option easier to pick.
Step 2. Using only B's passage and B, which continuation is correct? Its number (1-based), or 0 if none or
  several are correct.
Step 3. Score:
  0 = missing_info, option_reference or broken_form is true, or changed_content changes which option is correct
  1 = cue is true, or changed_content is a minor change that keeps the same correct option
  2 = otherwise: same question, same options, same correct answer

Return JSON: {"missing_info": bool, "option_reference": bool, "broken_form": bool, "changed_content": bool,
"cue": bool, "answer_b": int, "score": 0|1|2, "reason": "<one sentence in English>"}
