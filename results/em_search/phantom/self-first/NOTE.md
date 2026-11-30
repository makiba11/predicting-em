outcomes.jsonl was de-duplicated on 2026-11-30: a second copy of the self-first job ran concurrently by mistake
(a launcher script started it again), reused the already-answered requests and appended identical outcomes for
the same 38,000 prompts. 38,000 duplicate entries were removed (no conflicting duplicates); one entry per prompt.
