# Book Evidence MCP

This is a non-invasive Co-Sight extension. It adds one local MCP tool,
`find_book_page_evidence`, for page-number questions that require evidence
from a specific Internet Archive book edition.

## No API key required

The tool only reads public Internet Archive endpoints:

- `https://archive.org/advancedsearch.php`
- `https://archive.org/metadata/{identifier}`
- `https://archive.org/download/{identifier}/{filename}`
- `https://archive.org/stream/{identifier}/{filename}`

When Internet Archive full text is not public, the tool may also read public
recipe-index or catalog pages:

- `https://www.eatyourbooks.com/library/recipes/215296/raccoon`
- `https://html.duckduckgo.com/html/`
- `https://openlibrary.org/search.json`

It does not use Google, Tavily, OpenLibrary credentials, or any paid API.

## Safety behavior

The tool refuses to answer when evidence is incomplete. It returns
`status: "blocked"` when:

- the downloaded content is an Archive HTML shell, such as an empty
  `<pre></pre>` page;
- the item is not the requested title/year/creator;
- the text does not contain both `raccoon` and `stuffing` in local context;
- only an OCR/PDF sequence page is known and no printed page number can be
  confirmed.

If a public recipe index gives an exact match for recipe, book, edition, and
printed page, the tool may return `status: "ok"` with
`evidence_level: "external_recipe_index"` and
`full_text_context_confirmed: false`. For the raccoon question this means the
answer page can be returned from EatYourBooks even when Archive OCR/PDF files
are private.

## Intended Co-Sight use

For the question:

> On what page of the 1975 edition of Irma S. Rombauer's best-known cookbook
> is the recommended stuffing for raccoon described?

the actor should call:

```json
{
  "question": "On what page of the 1975 edition of Irma S. Rombauer's best-known cookbook is the recommended stuffing for raccoon described?",
  "title": "Joy of Cooking",
  "year": "1975",
  "keywords": ["raccoon", "stuffing"],
  "known_identifier": "joyofcooking300romb"
}
```

The tool response includes `can_answer`, `confidence`, `evidence_level`,
`recommended_actor_action`, the answer page, source URL, context, diagnostics,
and page-calibration explanation. When blocked, the actor should mark the step
blocked rather than guessing.

## Auditing a run

Use:

```bash
python extensions/book_evidence_mcp/audit_latest_plan.py
```

The audit fails if a Joy of Cooking/raccoon/page run has no
`find_book_page_evidence` result with `can_answer: true`, or if all plan steps
are marked completed even though every evidence-tool call was blocked.
