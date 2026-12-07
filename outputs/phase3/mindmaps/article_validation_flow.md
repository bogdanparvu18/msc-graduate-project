# Phase 3 — Sector 2: article-validation mind map

Design reference for vocabulary resolution and article/noun-usage checks within question validation. The function names, resource labels and connections reproduce the supplied flow diagram.

## Original diagram

![Phase 3 Sector 2 article-validation flow: S8 evidence and S1 terminology feed vocabulary resolution; CMUdict, Wiktionary, LemmInflect and spaCy support language checks; candidate validation leads to PASS, REVIEW or REJECTED.](article_validation_flow.png)

[Open the original image](article_validation_flow.png).

## Editable flow diagram

```mermaid
flowchart TD
    s8("S8 · Dovezi și adnotări") --> medical_class("Clasa medicală")
    medical_class --> resolve("resolve_class_lexicon()")
    s1("S1 · MST, CEST, SNOMED CT") --> resolve
    resolve --> surfaces("_resolved_query_surfaces()")
    surfaces --> roles("_role_spans()")

    cmudict("CMUdict") --> expected("_expected_article()")
    wiktionary("Wiktionary + LemmInflect") --> noun("_noun_usage()")
    spacy("spaCy") --> noun

    roles --> errors("_article_errors()")
    expected --> errors
    noun --> errors
    errors --> validate("_validate_candidate_pass()")

    validate --> pass_status("PASS")
    validate --> review_status("REVIEW")
    validate --> rejected_status("REJECTED")

    classDef step fill:#e5f3ff,stroke:#d6dce1,color:#075aa6;
    classDef passed fill:#f0faf3,stroke:#ddefdf,color:#2d7134;
    classDef review fill:#fff6f0,stroke:#f9e8da,color:#98441c;
    classDef rejected fill:#fff1f1,stroke:#ffdede,color:#111111;
    class s8,medical_class,s1,resolve,surfaces,roles,cmudict,expected,wiktionary,noun,spacy,errors,validate step;
    class pass_status passed;
    class review_status review;
    class rejected_status rejected;
```

The three branches converge at `_article_errors()`: approved query surfaces and their role spans, article selection, and noun usage. The resulting checks feed `_validate_candidate_pass()`, whose displayed outcomes are `PASS`, `REVIEW` and `REJECTED`.

[Back to Phase 3](../README.md) · [Phase 3 notebooks](../../../notebooks/phase3/)
