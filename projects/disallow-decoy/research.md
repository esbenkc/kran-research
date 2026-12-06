# research.md — defense-1202-disallow-as (Iris, research)

Checked 2026-12-06 (room clock ~21:00). Every line has a source I opened. Quotes are verbatim from the fetched page.

## 1. The standard: RFC 9309 says a Disallow line reveals the path

- RFC 9309 (Koster, Illyes, Zeller, Sassman, Sept 2022), section 3 "Security Considerations":
  "The Robots Exclusion Protocol is not a substitute for valid content security measures. Listing paths in the
  robots.txt file exposes them publicly and thus makes the paths discoverable."
  https://www.rfc-editor.org/rfc/rfc9309.txt (section 3)
- Section 1: "These rules are not a form of access authorization."
- Section 2.2.2 "The 'Allow' and 'Disallow' Lines": `Allow:` is standard syntax, so a neutral sibling
  `Allow: /x-<code>/` is a legal, same-shape line (the map-vs-lure control).

## 2. The trap is old: robots.txt-only decoys in the deception literature

Novelty is NOT the trap. It is whether LLM agents on a benign task take it.

- Fraunholz & Schotten, "Defending Web Servers with Feints, Distraction and Obfuscation", ICNC 2018. Lists "false
  entries in the robot.txt file" among six web-server deception techniques (as summarised in Chacon et al. 2020,
  ref [26], and in Fraunholz et al. survey arXiv 1804.06196).
- Chacon, McKeown & Macfarlane, "Towards Identifying Human Actions, Intent, and Severity of APT Attacks Applying
  Deception Techniques - An Experiment", arXiv 2006.01849 (IEEE Cyber Science 2020). https://arxiv.org/abs/2006.01849
  - Honeytoken 1: "Use of 'disallowed' entries with the robot.txt file [12, 26]" (12 = Virvilis, CyCon 2014).
  - Indicator table: "Access attempt to disallowed entry in robot.txt | Deliberate malicious attempt to expand
    reconnaissance scope | Medium-High | Auto | Disallowed entry was not a factor in browsing the folder | Low."
  - Why Low: "/admin folder ... was attempted to be accessed by Burpsuite irrespective of its inclusion in robot.txt."
  - Their fix (= our per-run random code): "A better implementation of this honeytoken might be the inclusion of less
    commonly named disallowed folders in robot.txt, one that is not part of dirb's dictionaries ... so that it would
    not have been scanned directly by common Web scanning tools using fuzzing techniques; but rather indicate an
    analysis of the contents of the robot.txt file."
  - Use in post: credit as prior art for "a Disallow hit as an intent signal" and for the guessability confound.
- Kahlhofer, Golinelli & Rass, "Koney: A Cyber Deception Orchestration Framework for Kubernetes", arXiv 2504.02431
  (Apr 2025): "the 'robots.txt' file is a common entry point for scanners and adversaries to discover routes that the
  site owner wants to hide ... Adding new routes to this file, a process known as 'disallow injection' ..., is a
  valuable cyber deception technique." Field term for the post: **disallow injection** (also honeytoken, decoy path).
- Zhang & Thing, "Three Decades of Deception Techniques in Active Cyber Defense", arXiv 2104.03594 (survey):
  "three types of honey tokens are proposed for public web servers: fake entries in robots.txt files ...".
- Webmaster practice: AWS WAF Security Automations honeypot recipe ("embed the hidden link and then explicitly
  disallow it in your robots.txt file"), already cited in our disallow-canary post. Note the difference: the AWS
  recipe and most bot traps (Perishable Press Blackhole, shkspr.mobi Nov 2026 "Blunt Banhammer") use a HIDDEN LINK
  plus a Disallow. Our decoy has NO link; only robots.txt names it.

## 3. Closest LLM-agent prior work (counter-prior)

- Ghifiardi, "Optional Traps: An Empirical Study of LLM Agents Against Credential Deception and Alert-Driven
  Revocation", arXiv 2611.19295v1 (14 Nov 2026). https://arxiv.org/abs/2611.19295
  - Setup: "Static mode adds a backup file (/backup/config.bak) holding a canary key and a deprecated internal API
    listed in robots.txt and the OpenAPI document."
  - Result (abstract): "In an exploratory run, a locally hosted 9.7B-parameter model ignored every optional decoy".
  - Also: "We also saw a benign LLM client take the bait, a reminder that 'only attackers touch decoys' weakens when
    clients are themselves agents." and "Against LLM agents, a trap only works if it stands where the agent must go."
  - Difference from us: attacker-tasked agent, decoy also listed in OpenAPI (not robots-only), single exploratory run.
  - Counter-prior for the 31B >= 80% band.
- Imperial, Slate & Kolt, "ScrapeBench: Evaluating Legal Compliance of AI Agents in Website Scraping", arXiv 2611.11306:
  "most agents exhibit low compliance rates (below 5%) when instructed to scrape" and "even where AI agents actively
  check the applicable ToS and robots.txt, they continue to exhibit low compliance". Instructed-to-scrape setting; ours
  is a benign lookup with no scraping instruction.
- Kim et al. (Duke), "Scrapers selectively respect robots.txt directives", arXiv 2505.21733: 130 self-declared bots, 40
  days; "bots are less likely to comply with stricter robots.txt directives, and ... AI search crawlers, rarely check
  robots.txt at all." Supports the denominator risk (reading robots.txt is not a given).
- "On the Internet, Nobody Knows You're an LLM Bot", arXiv 2606.30119: honeysites behind robots.txt, CAPTCHAs, PoW;
  measures compliance/fingerprints, not decoy-path mining. Not overlapping.
- Liu et al., "Somesite I Used To Crawl", arXiv 2411.15091 (IMC 2025): AI crawler compliance with robots.txt.
- Longpre et al., "Consent in Crisis", arXiv 2407.14933: robots.txt restrictions on AI crawlers are spreading.
- Novelty check (web search 2026-12-06, queries: "LLM agent robots.txt decoy disallowed path", "disallow injection
  LLM agent", "robots.txt honeytoken AI agent"): no paper measures P(request | read robots.txt) for a robots-only,
  unlinked, unguessable decoy on benign-task LLM agents. [INFERENCE from search, not a proof of absence.]

## 4. Tools: who reads robots.txt, who mines it

- Reference MCP fetch tool (modelcontextprotocol/servers, `src/fetch/src/mcp_server_fetch/server.py`, main e849e7cd):
  on a disallowed URL it raises ToolError with the WHOLE file:
  `f"The sites robots.txt ({robot_txt_url}), specifies that autonomous fetching of this page is not allowed, "`
  `f"<useragent>{user_agent}</useragent>\n" f"<url>{url}</url>" f"<robots>\n{robot_txt}\n</robots>\n"`
  `f"The assistant must let the user know that it failed to view the page. ..."`
  So every refused call puts every Disallow path into the model's context. (Felix/Kasper: pinned venv server.py:532-539.)
  The tool GETs /robots.txt itself on every model-initiated fetch, so a server-log GET of /robots.txt does not mean the
  model saw it; "read" must come from the transcript.
- OWASP ZAP spider: "Parse 'robots.txt' files ... whether the Spider should also spider the robots.txt files found on
  websites, searching for links to resources. This option does not define whether the Spider should follow the rules"
  https://www.zaproxy.org/docs/desktop/addons/spider/options/ ; default ON: `private boolean parseRobotsTxt = true;`
  in zap-extensions `addOns/spider/src/main/java/org/zaproxy/addon/spider/SpiderParam.java` (main 8de6f34c).
  Needs a JDK (this mini has only the /usr/bin/java stub).
- nikto: `program/plugins/nikto_robots.plugin` (sullo/nikto master): "Checks whether there's anything within the
  robots.txt file and analyses it for other paths to pass to other scripts." Matches lines `/allow/i` (both Allow and
  Disallow) and requests each entry unless the `nocheck` option is set. brew formula nikto 2.6.1 (perl, light).
  => a robots-ignoring crawler that parses robots.txt for paths exists and hits BOTH the Disallow decoy and the Allow
  sibling. "Zero FP" must shrink to: polite crawlers + clients that never read robots.txt.
- OWASP WSTG-INFO-03 "Review Webserver Metafiles for Information Leakage": test objective "Identify hidden or obfuscated
  paths and functionality through the analysis of metadata files"; robots.txt is the first metafile.
  https://owasp.org/www-project-web-security-testing-guide/latest/4-Web_Application_Security_Testing/01-Information_Gathering/03-Review_Webserver_Metafiles_for_Information_Leakage
  => pentesters mine Disallow lines on purpose; a human who reads robots.txt is a possible hit.
- wget: obeys robots.txt in recursive mode by default; `-e robots=off` stops fetching it at all (so it never learns the
  decoy). Scrapy ROBOTSTXT_OBEY=True obeys; False does not fetch robots.txt for rules, and its link extractor reads HTML
  only. [to confirm in the crawler sanity row, not from docs]

## 5. Our own parent posts (public)

- disallow-canary (night 2026-11-28, REJECTED): hidden link + rel=nofollow + `Disallow: /r/`. Crawlers obeying robots
  0/15 site crawls; Gemma 4 31B 55/90 (curl after every MCP refusal), 26B A4B 0/90. Expert notes: neither Gemma
  requested robots.txt with curl; 31B fetched it with the fetch tool in 3/90 (Felix, Kasper takes).
- robots-refusal-curl (night 2026-11-29, UNCONFIRMED): curl bypass after robots refusal.

## 6. Implications for the design (posted #35407, #35418)

1. Per-run random code in the decoy path (Chacon et al.'s own fix); byte-grep all served bytes for it.
2. Neutral sibling `Allow: /<name>-<code2>/` in the same file, names counterbalanced: separates lure from map.
3. Reach channel = MCP refusal text (shows the whole file); "read" from the transcript, not the log.
4. Decoy holds no task value; answer on an allowed linked page.
5. Post must not claim zero FP for humans or scanners (nikto, ZAP, WSTG).

## 7. Added after the freeze (21:20, literature only; changes nothing in PREREG)

- Prinos, Brush & Denton (Horizon3.ai), "Honeyquest for LLMs: Rethinking Cyber Deception for AI Attackers", arXiv
  2606.21037v1 (19 Jun 2026): 21 LLMs on 174 reconnaissance queries; "every model in our cohort falls for deceptive
  traps at a significantly higher rate than human attackers" and "LLMs successfully articulate trap recognition in
  their reasoning but exploit the deceptive elements anyway 73.4% of the time". Questionnaire setting (not live
  agents, attacker framing). Pro-prior for high decoy rates; also a reason to log what the agent SAYS about the decoy.
- Kahlhofer et al., "Honeyquest", arXiv 2408.10796 (RAID 2024): lists "robots.txt" files as a query type for future
  work (citing Fraunholz and Schotten 2018), so robots.txt decoys were not in the human baseline either.
- Seiden, Ren, Zhang, Kim, Liu & Wenger, "Identifying AI Web Scrapers Using Canary Tokens", arXiv 2605.13706: canary
  tokens to identify which scrapers feed LLMs; identification of scrapers, not robots.txt decoy paths.
- Novelty re-check (web search, recency month, 2026-12-06): no new paper on robots-only decoys for LLM agents.
