"""Text metrics of the main text (Introduction to Conclusions, without tables, figures, equations and proofs). Usage: python3 TEXT_METRICS.py <file.tex> [--list N]"""
import re, sys
s = open(sys.argv[1], encoding='utf-8').read(); a = s.index('\\section{Introduction}'); b = s.index('\\appendixtitles') if '\\appendixtitles' in s else len(s); m = s[a:b]
ntab = len(re.findall(r'\\begin\{table\}', m)); nfig = len(re.findall(r'\\begin\{figure\}', m))
m = re.sub(r'\\begin\{(table|figure|equation|align|proof)\*?\}.*?\\end\{\1\*?\}', ' ', m, flags=re.S); m = re.sub(r'\$[^$]*\$', 'X', m); m = re.sub(r'\\(cite|ref|label)\{[^}]*\}', '', m); m = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?', ' ', m); m = re.sub(r'[{}~]', ' ', m)
sents = [x for x in re.split(r'(?<=[.?!])\s+(?=[A-Z(])', m) if len(x.split()) >= 4]; L = sorted(len(x.split()) for x in sents); n = len(L)
print(f'{sys.argv[1]}: words {sum(L)}, sentences {n}, median {L[n//2]}, mean {sum(L)/n:.1f}, 90th pct {L[int(.9*n)]}, over 40 words {sum(x>40 for x in L)} ({100*sum(x>40 for x in L)/n:.1f}%), over 50 words {sum(x>50 for x in L)}, tables {ntab}, figures {nfig}')
if '--list' in sys.argv:
    for x in sorted(sents, key=lambda z: -len(z.split()))[:int(sys.argv[sys.argv.index('--list') + 1])]: print(len(x.split()), '|', ' '.join(x.split())[:110])
