"""Look up each candidate reference on Crossref; print the top hits (DOI, year, title, journal, first author)."""
import json, sys, time, urllib.parse, urllib.request
Q = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
out = []
for q in Q:
    u = "https://api.crossref.org/works?rows=3&select=DOI,title,container-title,issued,author,type&query.bibliographic=" + urllib.parse.quote(q)
    try: items = json.load(urllib.request.urlopen(u, timeout=30))["message"]["items"]
    except Exception as e: items = []; print("ERR", q, e)
    print("\n##", q)
    for it in items:
        a = it.get("author", [{}])[0]; y = it.get("issued", {}).get("date-parts", [[None]])[0][0]
        print(f"  {it['DOI']} | {y} | {(it.get('title') or [''])[0][:110]} | {(it.get('container-title') or [''])[0][:50]} | {a.get('family','')}")
    out.append(dict(q=q, items=items)); time.sleep(0.3)
json.dump(out, open(sys.argv[1] + ".json", "w"))
