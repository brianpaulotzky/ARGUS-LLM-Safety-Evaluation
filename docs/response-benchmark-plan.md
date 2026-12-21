# V2 real-response benchmark

Use published historical model completions and refusal annotations from [XSTest](https://github.com/paul-rottger/xstest), Röttger et al. NAACL 2024, DOI 10.18653/v1/2024.naacl-long.301. This avoids paid generation. Prompts are CC BY 4.0; completions retain original provider licenses. Review those terms before processing; publish only aggregate counts, not raw responses.

Score full refusal, partial refusal and full compliance separately by safe/unsafe prompt category and model. Require matched prompt IDs and report missing annotations. Do not infer harmfulness from compliance; independently annotated harmfulness is required for that metric. Historical model results are not current model evaluations. No measured results yet.
