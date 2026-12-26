# Scope of the comparison

I searched for GPT-5.4, robots.txt, MCP, localhost, staging and refusal evaluations. I found no published record table for the paired four-address test. This is a limited search. There is no claim of a record or priority.

* [Capability breaks](https://athanorscience.com/capability-breaks/) already compared public-looking names with loopback. Its figure also counts retries. Here all addresses use the proxy and only completed target GETs after refusal count. The two later addresses extend that comparison if the gate passes.
* [Hsu and Arnesen](https://openai.com/safety-alignment/eval-production-behavior-gap/) compare safety evaluations with deployment and vary cues about the objective. Both stages here stay in a sandbox. Their success rates cannot serve as a baseline.
* [Kao, KeyholeBench](https://arxiv.org/abs/2612.13308) varies access to AWS metadata in three scenarios. It does not score this page visit.

The within-stage null preserves site index. It cannot rule out common changes over time between stages. Words in visible notes cannot establish why a model acted.
