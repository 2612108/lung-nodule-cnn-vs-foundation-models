"""Reference database: key -> DOI. fetch() downloads CSL-JSON from doi.org (cached in refs_cache.json) and
fmt() renders the European Radiology style: up to 6 authors listed, otherwise first 3 + 'et al'; (Year) Title. Journal Vol:pages. DOI."""
import json, os, re, time, urllib.request

H = os.path.dirname(os.path.abspath(__file__))
DOI = dict(
    nlst="10.1056/NEJMoa1102873", nelson="10.1056/NEJMoa1911793", brock="10.1056/NEJMoa1214726", fleischner="10.1148/radiol.2017161659",
    ardila="10.1038/s41591-019-0447-x", venk21="10.1148/radiol.2021204433", sybil="10.1200/JCO.22.01345", peeters="10.1007/s00330-024-10714-7",
    mortani="10.1093/radadv/umag003", yu22="10.1148/ryai.210064", varo="10.1038/s41746-022-00592-y", moor="10.1038/s41586-023-05881-4",
    zhangmet="10.1016/j.media.2023.102996", paschali="10.1148/radiol.240597", rajendran="10.1016/j.media.2026.104293",
    fmcib="10.1038/s42256-024-00807-9", ctfm="10.48550/arXiv.2501.09001", stard="10.1136/bmj.h5527", claim="10.1148/ryai.240300",
    nlsttcia="10.7937/TCIA.HMQ8-J677", luna25img="10.5281/zenodo.14223624", luna25ann="10.5281/zenodo.14673658", luna25design="10.5281/zenodo.15094631",
    idc="10.1148/rg.230180", tcia="10.1007/s10278-013-9622-7", sybilds="10.5281/zenodo.15643334", nlstseg="10.5281/zenodo.17362624",
    lidc="10.1118/1.3528204", lidcnlst="10.7937/Y2DX-E334", resnet="10.1109/CVPR.2016.90", hara="10.1109/CVPR.2018.00685",
    efron="10.1201/9780429246593", rethink="10.1109/ICCV.2019.00502", taher="10.1016/j.media.2025.103487", gokcan="10.1109/TIPTEKNO68206.2025.11270133",
    venk23="10.1148/radiol.223308", horeweg="10.1016/S1470-2045(14)70389-4", zhang23er="10.1007/s00330-023-10518-1",
    ctclip="10.1038/s41551-025-01599-y", raddino="10.1038/s42256-024-00965-w", medsam="10.1038/s41467-024-44824-z", genesis="10.1016/j.media.2020.101840",
    swin="10.1109/CVPR52688.2022.02007", krishnan="10.1038/s41551-022-00914-1", geirhos="10.1038/s42256-020-00257-z", xue="10.1016/j.compmedimag.2025.102511",
    setio="10.1016/j.media.2017.06.015", liao="10.1109/TNNLS.2019.2892409", bray="10.3322/caac.21834", veasey="10.1109/OJEMB.2020.3023614",
    tripod="10.1136/bmj-2023-078378", lighter="10.21105/joss.08101", jiang26="10.1007/s00330-026-12825-9",
    # added for the resubmission (all checked on Crossref 20/12/2026)
    chetan22="10.1007/s00330-022-08635-4", piskorski25="10.1007/s00330-024-11256-8", dinnessen26="10.1007/s00330-026-12787-y",
    kim20="10.1007/s00330-020-07513-1", winkler15="10.1007/s00330-015-3689-0", woerner24="10.1007/978-3-031-73471-7_4",
    doerrich25="10.1038/s41598-025-92156-9", isensee24="10.1007/978-3-031-72114-4_47", merlin26="10.1038/s41586-026-10181-8",
    uclif26="10.1148/rycan.250360", vickers06="10.1177/0272989X06295361",
)
CACHE = f"{H}/refs_cache.json"


def fetch(keys):
    c = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for k in keys:
        if k in c: continue
        rq = urllib.request.Request("https://doi.org/" + DOI[k], headers={"Accept": "application/vnd.citationstyles.csl+json"})
        c[k] = json.load(urllib.request.urlopen(rq, timeout=30)); time.sleep(0.2)
        json.dump(c, open(CACHE, "w"), indent=0)
    return c


def _name(a):
    if "family" not in a: return a.get("literal", a.get("name", ""))
    ini = "".join(p[0] for p in re.split(r"[\s\-\.]+", a.get("given", "")) if p)
    return f"{a['family']} {ini}".strip()


ABBR = {"Medical Image Analysis": "Med Image Anal", "Radiology: Artificial Intelligence": "Radiol Artif Intell", "JCO": "J Clin Oncol",
        "npj Digit. Med.": "NPJ Digit Med", "Medical Physics": "Med Phys", "RadioGraphics": "Radiographics", "The Lancet Oncology": "Lancet Oncol",
        "Nat. Biomed. Eng": "Nat Biomed Eng", "Computerized Medical Imaging and Graphics": "Comput Med Imaging Graph",
        "IEEE Trans. Neural Netw. Learning Syst.": "IEEE Trans Neural Netw Learn Syst", "CA A Cancer J Clinicians": "CA Cancer J Clin",
        "IEEE Open J. Eng. Med. Biol.": "IEEE Open J Eng Med Biol", "Radiology Advances": "Radiol Adv", "JOSS": "J Open Source Softw",
        "Sci Rep": "Sci Rep", "Radiology: Imaging Cancer": "Radiol Imaging Cancer", "Med Decis Making": "Med Decis Making",
        "Lecture Notes in Computer Science": "Lecture Notes in Computer Science"}
FIX = {"BAUDOT P": "Baudot P", "VOYTON CM": "Voyton CM", "JWL Aerts H": "Aerts HJWL", "Dollar P": "Dollár P",
       "Vaidhya Venkadesh K": "Venkadesh KV", "The National Lung Screening Trial Research Team": "National Lung Screening Trial Research Team",
       "W. Wille MMW": "Wille MMW"}
# reviewer Ref 1: print-issue year so that year and volume agree; Ref 7: conference name with its abbreviation
YEAR = {"zhang23er": 2024, "kim20": 2021, "woerner24": 2025}  # print-issue year (online-first year differs)
BOOK = {"woerner24": "Foundation Models for General Medical AI",  # book titles as listed on Crossref
        "isensee24": "Medical Image Computing and Computer Assisted Intervention – MICCAI 2024"}
CONT = {"hara": "2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)"}


def fmt(m, key):
    au = m.get("author", [])
    names = [FIX.get(_name(a), _name(a)) for a in au]
    who = ", ".join(names) if len(names) <= 6 else ", ".join(names[:3]) + " et al"
    if not who: who = m.get("publisher", "")
    y = YEAR.get(key) or (m.get("issued") or m.get("published") or {}).get("date-parts", [[None]])[0][0]
    title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.get("title", ""))).strip().rstrip(".")
    typ = m.get("type", "")
    cont = m.get("container-title-short") or m.get("container-title") or ""
    if isinstance(cont, list): cont = cont[0] if cont else ""
    cont = CONT.get(key) or ABBR.get(cont, cont)
    doi = DOI[key]
    if typ in ("dataset",) or doi.startswith(("10.5281", "10.7937")):
        src = f"[Dataset]. {m.get('publisher', '')}"
    elif doi.startswith("10.48550"):
        src = "arXiv [preprint]"
    elif typ == "book-chapter":  # Springer LNCS chapters: book title, series, publisher, pages
        ct = m.get("container-title") or []; ct = [ct] if isinstance(ct, str) else ct
        book = [c for c in ct if c != "Lecture Notes in Computer Science"] or [BOOK.get(key, "")]
        src = f"In: {book[0] if book else ''}. Lecture Notes in Computer Science. Springer, Cham" + (f", pp {m['page']}" if m.get("page") else "")
    elif typ in ("proceedings-article", "paper-conference"):
        src = f"In: {cont}" + (f", pp {m['page']}" if m.get("page") else "")
    elif typ == "book":
        src = m.get("publisher", "")
    else:
        vol = m.get("volume", "") or ("351" if key == "stard" else ""); pg = m.get("page", "") or m.get("article-number", "")
        src = cont + (f" {vol}" if vol else "") + (f":{pg}" if pg else "")
        src = src.replace(" :", ":")
    title = title.replace("?.", "?")
    return f"{who} ({y}) {title}{'' if title.endswith('?') else '.'} {src}. https://doi.org/{doi}"
