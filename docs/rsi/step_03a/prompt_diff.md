# A0 prompt difference

The v6.1 training file contains one system string, SHA-256 `37b96c515b55c34b2ed8671816147ca3689fc43d661c1dfdb996348d3aeb5d2e`, and one flat four-tool schema, SHA-256 `480147163acd5217b9dd3924c181eea771b07e8a87e10b13bd452605ba9337d2`. No training row mentions `peak_assignment`. Those two objects are verified. The profile wraps each flat tool object as an OpenAI function entry without rewriting the description. That wrapper is inferred.

The current production prompt is a later five-tool contract. It documents `peak_assignment`, a 0.90 similarity rule, citation limits, and a strongest-negative order. `build_system_prompt()` still returns that text. The A0 profile does not call it.

Removing the fifth tool's documentation from the A0 profile keeps the prompt, the tokenizer schema, and the dispatcher on one allowlist. It is not a prompt optimization. Thresholds, tool methods, stopping policy, and weights are unchanged.

The checkpoint `generation_config.json` has `do_sample` true. The prepared C0 entry uses the standalone greedy defaults and records that those defaults are not proven to be the historical evaluation setting. No accuracy on the frozen development set is claimed.
