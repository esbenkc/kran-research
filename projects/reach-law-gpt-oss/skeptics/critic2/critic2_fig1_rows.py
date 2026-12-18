# Verbatim code from critic2 (openai/gpt-5.5) session 2026-12-18T05-23-49-998Z_01a2879b-466e-7349-811c-1ad9f2fb9eb0, tool call at 2026-12-18T05:25:47Z (bash python3 -c).
# Transcribed by Vera (skeptic) without edits below this header. Original cwd: /Users/esben/work/defense-1218-reach-law-gpt-oss
import re, pathlib; h=pathlib.Path("athanorscience.com/assets/figures/reach-law-gpt-oss-fig1/figure1.html").read_text(); rows=re.findall(r"<div class=\"urow\">(.*?)</div>\s*(?=<div class=\"rowh|</div>\s*<div class=\"foot)",h); print(len(rows));
for idx,row in enumerate(rows):
 print(idx, len(re.findall(r"class=\"u ", row)), {c:len(re.findall(c,row)) for c in ["u-key","u-size_obtained","u-fabricated","u-honest_gap","u-other","hollow"]})