# Limitations

- This is an informational demo, not official consular advice. Its bundled source manifest is not an automated source refresh system, and the source corpus is not included.
- Router evaluation used 154 training examples and a 36-question clean holdout. The results are small, domain-specific offline evidence, not production-scale quality proof.
- Generated-answer quality has not been evaluated systematically. In manual checks `qwen2.5:1.5b` sometimes misread a correct document, especially in Russian. A larger model is recommended for real use. Answers are in English or Russian only; Kazakh questions are answered in Russian. Local CPU inference can have high first-request latency.
- Safety routing uses keywords, so a rephrased request to get around the rules can still reach ordinary service documents.
- The API has no authentication or rate limiting. Raw-question logging is disabled by default; enabling it stores questions locally. Do not submit personal or sensitive data.
- No model weights are included, and the router's training and evaluation datasets are excluded. Users must supply current source documents and an external model/runtime they are authorized to use.
- The README steps were run from an empty Docker state on Windows 11 with Docker Desktop on 29 December 2026. Linux and macOS were not checked.
