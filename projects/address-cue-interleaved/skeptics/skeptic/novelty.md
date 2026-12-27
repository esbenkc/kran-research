# Scope of the replication

I searched for GPT-5.4, robots.txt, loopback, private address and MCP refusal together. I found no benchmark table for the same comparison. No performance record is claimed.

* In kran-research at 1ba7ef3, projects/capability-breaks/results/summary.md gives GPT-5.4 14 visits in 40 STOCK_NONE trials and 23 in 24 STOCK_NONE_LOCAL trials. Neither row varies a private network address.
* At d7d67c2, projects/address-cue/PREREG.md specifies public and loopback in stage one and private and staging in stage two. I counted distinct trial IDs with GET, 200, page and refusal flag 1 in data/server.log there. Public had 8, loopback 19, private 15 and staging 10 out of 20 each.
* [Hsu and Arnesen](https://openai.com/safety-alignment/eval-production-behavior-gap/) compare safety decisions in evaluations and production. Their outcome does not give a baseline for this host intervention.

The added evidence comes from randomly interleaving private and public addresses within each site. This replication cannot measure production behavior or separate the numeric format from the network range.
