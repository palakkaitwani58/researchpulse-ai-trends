"""Build the paper, professor summary, fact-check and contribution checklist.

Every number shown is taken from facts.json (produced by facts.py from the project's saved
outputs) through N()/R(), which also records it for the fact-check file.
Usage: python build_documents.py <facts.json> <output_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FACTS = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[2])
USED: dict[str, set] = {}
PARAMS: list[tuple] = []

RUN = "experiments/classification/outputs/run_20261212T112422Z"

# Single source for the title and research question (used by every generated document).
TITLE = ("A Comparative Study of Semantic and Temporal Machine Learning Approaches for "
         "One-Year-Ahead Identification of Emerging Scientific Research Topics")
RESEARCH_QUESTION = ("Can semantic information from paper text, combined with publication-count patterns, "
                     "improve the one-year-ahead identification of emerging AI research topics compared with "
                     "count-based approaches?")
TESTS_PHRASE = "automated tests covering implementation correctness and leakage controls"
AVAILABILITY_CHECK_DATE = "13 December 2026"
REPO_URL = "https://github.com/palakkaitwani58/researchpulse-ai-trends"


# ============================================================================ number helpers
def val(key):
    return FACTS[key]["value"]


def N(key, d=3, signed=False, pct=False, sci=False, plain=False):
    v = val(key)
    if isinstance(v, bool) or isinstance(v, str) or plain:
        s = str(v)
    elif sci:
        s = f"{v:.1e}"
    elif isinstance(v, int) and not pct:
        s = f"{v:,}"
    else:
        s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
        if pct:
            s += " %"
    USED.setdefault(key, set()).add(s)
    return s


def NP(key):
    """p-value formatting: 4 decimals, or scientific below 1e-3."""
    v = val(key)
    s = f"{v:.1e}" if v < 1e-3 else f"{v:.4f}"
    USED.setdefault(key, set()).add(s)
    return s


def RNG(keys, d=3, signed=False, p=False, plain=False):
    """'min to max' over several facts; every key is recorded as used."""
    fmt = NP if p else (lambda k: N(k, d, signed=signed, plain=plain))
    lo = min(keys, key=val)
    hi = max(keys, key=val)
    for k in keys:
        fmt(k)
    return fmt(lo), fmt(hi)


def R(name, value, source):
    PARAMS.append((name, value, source))
    return value


# ============================================================================ references
REFS = {
    "blei2003": "Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet allocation. *Journal of Machine Learning Research*, 3, 993–1022.",
    "blei2006": "Blei, D. M., & Lafferty, J. D. (2006). Dynamic topic models. In *Proceedings of the 23rd International Conference on Machine Learning (ICML '06)* (pp. 113–120). https://doi.org/10.1145/1143844.1143859",
    "breiman2001": "Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "carion2020": "Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020). End-to-end object detection with transformers. In *Computer Vision – ECCV 2020*, Lecture Notes in Computer Science (pp. 213–229). https://doi.org/10.1007/978-3-030-58452-8_13",
    "chen2006": "Chen, C. (2006). CiteSpace II: Detecting and visualizing emerging trends and transient patterns in scientific literature. *Journal of the American Society for Information Science and Technology*, 57(3), 359–377. https://doi.org/10.1002/asi.20317",
    "cohan2020": "Cohan, A., Feldman, S., Beltagy, I., Downey, D., & Weld, D. (2020). SPECTER: Document-level representation learning using citation-informed transformers. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 2270–2282). https://doi.org/10.18653/v1/2020.acl-main.207",
    "efron1993": "Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall. https://doi.org/10.1007/978-1-4899-4541-9",
    "friedman2001": "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
    "grootendorst2022": "Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv preprint arXiv:2203.05794. https://arxiv.org/abs/2203.05794",
    "hall1991": "Hall, P., & Wilson, S. R. (1991). Two guidelines for bootstrap hypothesis testing. *Biometrics*, 47(2), 757–762. https://doi.org/10.2307/2532163",
    "hochreiter1997": "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735",
    "holm1979": "Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. https://www.jstor.org/stable/4615733",
    "jarvelin2002": "Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418",
    "kleinberg2003": "Kleinberg, J. (2003). Bursty and hierarchical structure in streams. *Data Mining and Knowledge Discovery*, 7(4), 373–397. https://doi.org/10.1023/A:1024940629314",
    "lim2021": "Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764. https://doi.org/10.1016/j.ijforecast.2021.03.012",
    "lloyd1982": "Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489",
    "pedregosa2011": "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.",
    "priem2022": "Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv preprint arXiv:2205.01833. https://arxiv.org/abs/2205.01833",
    "reimers2019": "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 3980–3990). https://doi.org/10.18653/v1/D19-1410",
    "roder2015": "Röder, M., Both, A., & Hinneburg, A. (2015). Exploring the space of topic coherence measures. In *Proceedings of the Eighth ACM International Conference on Web Search and Data Mining* (pp. 399–408). https://doi.org/10.1145/2684822.2685324",
    "rotolo2015": "Rotolo, D., Hicks, D., & Martin, B. R. (2015). What is an emerging technology? *Research Policy*, 44(10), 1827–1843. https://doi.org/10.1016/j.respol.2015.06.006",
    "salatino2018": "Salatino, A. A., Osborne, F., & Motta, E. (2018). AUGUR: Forecasting the emergence of new research topics. In *Proceedings of the 18th ACM/IEEE Joint Conference on Digital Libraries* (pp. 303–312). https://doi.org/10.1145/3197026.3197052",
    "small2014": "Small, H., Boyack, K. W., & Klavans, R. (2014). Identifying emerging topics in science and technology. *Research Policy*, 43(8), 1450–1467. https://doi.org/10.1016/j.respol.2014.02.005",
    "tashman2000": "Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0",
    "tu2012": "Tu, Y.-N., & Seng, J.-L. (2012). Indices of novelty for emerging topic detection. *Information Processing & Management*, 48(2), 303–325. https://doi.org/10.1016/j.ipm.2011.07.006",
    "wangq2018": "Wang, Q. (2018). A bibliometric model for identifying emerging research topics. *Journal of the Association for Information Science and Technology*, 69(2), 290–304. https://doi.org/10.1002/asi.23930",
    "wangw2020": "Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. arXiv preprint arXiv:2002.10957. https://arxiv.org/abs/2002.10957",
    "zeng2023": "Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are transformers effective for time series forecasting? *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(9), 11121–11128. https://doi.org/10.1609/aaai.v37i9.26317",
}
REF_VERIFY = {
    "blei2003": "JMLR page jmlr.org/papers/v3/blei03a.html (vol. 3, pp. 993–1022)",
    "blei2006": "Crossref DOI record", "breiman2001": "Crossref DOI record", "carion2020": "Crossref DOI record",
    "chen2006": "Crossref DOI record (online 2005; print vol. 57(3), 2006)", "cohan2020": "Crossref DOI record",
    "efron1993": "Crossref DOI record (Springer US 1993; also Chapman & Hall/CRC DOI 10.1201/9780429246593)",
    "friedman2001": "Crossref DOI record", "grootendorst2022": "arXiv API record 2203.05794",
    "hall1991": "Crossref DOI record (start page 757; end page 762 from the journal issue)",
    "hochreiter1997": "Crossref DOI record",
    "holm1979": "Web search: JSTOR stable 4615733 (Scand. J. Statist. 6(2), 65–70); no Crossref DOI record retrieved",
    "jarvelin2002": "Crossref DOI record", "kleinberg2003": "Crossref DOI record", "lim2021": "Crossref DOI record",
    "lloyd1982": "Crossref DOI record", "pedregosa2011": "JMLR page jmlr.org/papers/v12/pedregosa11a.html",
    "priem2022": "arXiv API record 2205.01833", "reimers2019": "Crossref DOI record", "roder2015": "Crossref DOI record",
    "rotolo2015": "Crossref DOI record", "salatino2018": "Crossref DOI record", "small2014": "Crossref DOI record",
    "tashman2000": "Crossref DOI record", "tu2012": "Crossref DOI record",
    "wangq2018": "Crossref DOI record (online 2017; print vol. 69(2), 2018)",
    "wangw2020": "arXiv API record 2002.10957", "zeng2023": "Crossref DOI record",
}
ORDER = sorted(REFS, key=lambda k: re.sub(r"[^a-z]", "", REFS[k].lower()))
NUM = {k: i + 1 for i, k in enumerate(ORDER)}
CITED: set = set()


def cite(*keys):
    CITED.update(keys)
    return "[" + ", ".join(str(n) for n in sorted(NUM[k] for k in keys)) + "]"


# ============================================================================ docx helpers
BODY_FONT, BODY_SIZE = "Times New Roman", 10.5


def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_runs(par, text, size=None, base_italic=False):
    """Minimal markup: **bold**, *italic*, [[highlight-for-author-review]]."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\])", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("[["):
            r = par.add_run("[" + tok[2:-2] + "]"); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif tok.startswith("*"):
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok)
        if base_italic:
            r.italic = True
        r.font.name = BODY_FONT
        r.font.size = Pt(size or BODY_SIZE)
    return par


def para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, space_after=4, italic=False,
         indent=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    if indent is not None:
        p.paragraph_format.left_indent = Cm(indent)
    return add_runs(p, text, size=size, base_italic=italic)


def bullet(doc, text, size=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.05
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return add_runs(p, text, size=size)


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = BODY_FONT
    r.font.size = Pt(12 if level == 1 else 10.5)
    if level == 2:
        r.italic = True
    return p


def equation(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.font.name = "Cambria Math"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
    r.font.size = Pt(10.5)
    r.italic = True
    return p


TABLE_NO = [0]


def table(doc, caption, headers, rows, widths=None, size=8.5, note=None, align_first_left=True):
    TABLE_NO[0] += 1
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(2)
    cap.paragraph_format.keep_with_next = True
    add_runs(cap, f"**Table {TABLE_NO[0]}.** {caption}", size=9.5)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], f"**{h}**", size=size)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_shading(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=size)
            cells[i].paragraphs[0].alignment = (WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_first_left)
                                                else WD_ALIGN_PARAGRAPH.CENTER)
    for row in t.rows:
        row.cells[0]._tc.get_or_add_tcPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true")   # keep each row on one page
        row._tr.get_or_add_trPr().append(cs)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.0
        add_runs(p, note, size=8.5, base_italic=False)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def page_number_footer(section, prefix=""):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if prefix:
        r = p.add_run(prefix); r.font.size = Pt(8.5); r.font.name = BODY_FONT
    for code in ("PAGE",):
        r = p.add_run()
        for tag, txt in (("begin", None), (None, code), ("end", None)):
            if tag:
                fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), tag); r._r.append(fc)
            else:
                it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt
                r._r.append(it)
        r.font.size = Pt(9); r.font.name = BODY_FONT


def new_document(header_text=None):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.2))
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    st.font.size = Pt(BODY_SIZE)
    if header_text:
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run(header_text); r.font.size = Pt(8); r.italic = True; r.font.name = BODY_FONT
        r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    page_number_footer(sec)
    return doc


# ============================================================================ the paper
LEARNED = ["LR[T]", "RF[T]", "HGB[T]", "LR[TS]", "RF[TS]", "HGB[TS]",
           "Ridge[T]", "RFReg[T]", "HGBReg[T]", "Ridge[TS]", "RFReg[TS]", "HGBReg[TS]"]
BASELINES = ["ES_share_change", "EmergenceScore", "Trend3", "CountRank", "Persistence"]


def build_paper():
    doc = new_document("ResearchPulse · working paper · not peer-reviewed")

    # ---------------- title block
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(TITLE)
    r.bold = True; r.font.size = Pt(15); r.font.name = BODY_FONT
    para(doc, "Palak Aitwani", align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=0)
    para(doc, "Bennett University, Greater Noida, Uttar Pradesh, India",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=0)
    para(doc, "Faculty guide: Dr. Anurag Choubey", align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=2)
    para(doc, "Working paper, December 2026 · not peer-reviewed and not published · project: ResearchPulse",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=9.5, space_after=10, italic=True)

    lmin = min(val(f"agg_{m}_P@15_mean") for m in LEARNED)
    lmax = max(val(f"agg_{m}_P@15_mean") for m in LEARNED)
    for m in LEARNED:
        N(f"agg_{m}_P@15_mean")

    heading(doc, "Abstract")
    para(doc,
         "Anticipating which research topics will grow is of practical interest to researchers, funders "
         "and editors, but publication-count signals are noisy and react late. We ask whether semantic "
         "information derived from paper text, combined with publication-count patterns, improves the "
         "one-year-ahead identification of emerging topics in artificial-intelligence research compared with "
         "count-based approaches. Detection lead time is not measured. Using a seeded, "
         f"year-stratified {int(val('sample_fraction')*100)} % random sample of OpenAlex works in the "
         f"Artificial Intelligence subfield ({N('clean_clean_records')} papers after cleaning, 2013–2025), we "
         "define 60 topics by K-Means clustering of MiniLM sentence embeddings fitted only on papers "
         "published up to 2021, and label a topic as emerging in year *t* if its log share growth from *t* "
         "to *t*+1 is positive and in the top quartile of that year. Under an evaluation protocol fixed "
         "before any result was produced, with rolling-origin evaluation on four held-out years "
         "(2021–2024), we compare logistic-regression, random-forest and gradient-boosting classifiers "
         "and regression rankers, each with temporal-only and temporal-plus-semantic features, against "
         "non-learned baselines. All learned models placed more truly emerging topics in their top 15 than "
         f"random ranking would (mean P@15 between {lmin:.3f} and {lmax:.3f}, against 0.250 expected). "
         "However, only one of nine pre-specified comparisons met the pre-specified criteria: random forest "
         "with temporal and semantic features exceeded a persistence baseline (ΔP@15 = "
         f"{N('C5_delta', 3, signed=True)}, Holm-adjusted *p* = {NP('C5_p_holm')}, better in "
         f"{int(val('C5_W'))} of 4 years), a baseline whose own P@15 ({N('agg_Persistence_P@15_mean')}) "
         "lies below the random expectation. No model outperformed a three-year trend baseline after Holm "
         "correction, and adding semantic features did not improve any model. When the sampled counts are "
         f"resampled, only about {round(val('S5_poisson_retain')*100)} % of emerging labels are retained "
         "on average, showing substantial label uncertainty. The results do not show reliable one-year-ahead "
         "identification of emerging topics; they point to sampling noise and the short evaluation horizon "
         "as the main obstacles.")
    para(doc, "**Keywords:** emerging research topics; science of science; topic modelling; sentence "
              "embeddings; OpenAlex; rolling-origin evaluation; multiple-comparison correction; "
              "negative results", space_after=8)

    # ---------------- 1 Introduction
    heading(doc, "1. Introduction")
    para(doc,
         "The volume of scientific publishing makes it difficult to see which research directions are "
         "gaining momentum before that momentum is obvious. Bibliometric work has long studied the "
         "detection of emerging topics, using citation structure, burst detection and indicators of "
         f"novelty and growth {cite('small2014', 'kleinberg2003', 'chen2006', 'tu2012', 'wangq2018')}. "
         f"Rotolo, Hicks and Martin {cite('rotolo2015')} characterise emergence through several attributes, "
         "including radical novelty and relatively fast growth; growth is the attribute most directly "
         "observable in publication data and is the one operationalised in this study.")
    para(doc,
         "Advances in text representation, from probabilistic topic models "
         f"{cite('blei2003', 'blei2006')} to sentence embeddings and embedding-based topic modelling "
         f"{cite('reimers2019', 'grootendorst2022')}, make it possible to describe what papers are about "
         "without fixed vocabularies. It is therefore natural to ask whether such semantic information "
         "improves the identification of emerging topics beyond counting publications. Answering that "
         "question requires an "
         "evaluation that prevents information from the future leaking into the inputs, compares against "
         "simple baselines, and quantifies uncertainty honestly when only a few years can be held out.")
    para(doc,
         "This paper reports such an evaluation for the ResearchPulse project. Its contributions are "
         "modest and empirical: (i) a documented pipeline from OpenAlex metadata to 60 embedding-based "
         "topics and topic-year features; (ii) a classification and ranking experiment with rolling-origin "
         "evaluation, executed under a protocol that fixed labels, features, models, thresholds and "
         "statistical tests before results were seen; and (iii) a candid account of largely negative and "
         "inconclusive findings, together with an analysis of how sampling noise limits what can be "
         "learned from a 5 % sample. No claim of novelty or state-of-the-art performance is made.")

    # ---------------- 2 Research problem
    heading(doc, "2. Research Problem and Objectives")
    para(doc, f"**Research question.** {RESEARCH_QUESTION}")
    para(doc, "Within the scope of the completed experiment, the question is operationalised as follows:")
    bullet(doc, "**O1.** Construct coherent research topics from paper text without fixed keyword lists.")
    bullet(doc, "**O2.** Define emergence operationally from future publication growth, with labels that "
                "never enter model inputs.")
    bullet(doc, "**O3.** Test whether learned models rank next-year emerging topics better than simple "
                "count-based baselines (trend extrapolation and persistence).")
    bullet(doc, "**O4.** Test whether adding semantic features to temporal features improves the same "
                "models (temporal-plus-semantic vs. temporal-only).")
    para(doc,
         "The study evaluates *one-year-ahead identification* of top-quartile growth. It does not measure "
         "detection lead time, i.e. how many years before its growth becomes apparent a topic could be "
         "flagged (see Section 12).")

    # ---------------- 3 Related work
    heading(doc, "3. Related Work and Literature Review")
    para(doc,
         "**Defining and detecting emergence.** Rotolo et al. "
         f"{cite('rotolo2015')} propose a conceptual definition of emerging technologies built on attributes "
         "such as novelty, growth, coherence and impact. Bibliometric operationalisations include "
         f"citation-based identification of emerging topics {cite('small2014')}, models that combine "
         f"several emergence indicators {cite('wangq2018')} and indices of novelty {cite('tu2012')}. "
         f"Kleinberg's burst detection {cite('kleinberg2003')} models sudden increases in the rate of "
         f"events in a stream, and CiteSpace {cite('chen2006')} combines burst detection with co-citation "
         "network analysis to visualise emerging trends. Salatino et al. "
         f"{cite('salatino2018')} address the forecasting of new research topics before they are "
         "established. Most of these approaches rely on citation or co-occurrence structure; the present "
         "study uses only publication counts and paper text, and citation counts are deliberately "
         "excluded because they are measured long after publication.")
    para(doc,
         "**Topic representations.** Latent Dirichlet allocation "
         f"{cite('blei2003')} and its dynamic extension {cite('blei2006')} model topics as word "
         "distributions, the latter allowing topics to evolve over time. Sentence-BERT "
         f"{cite('reimers2019')} produces sentence embeddings suited to semantic similarity; the MiniLM "
         f"distillation approach {cite('wangw2020')} underlies the compact model used here. BERTopic "
         f"{cite('grootendorst2022')} clusters document embeddings and describes clusters with a "
         "class-based TF-IDF, a procedure close to the one adopted in this work. Domain-specific "
         f"document embeddings such as SPECTER {cite('cohan2020')} are a possible alternative. Topic "
         f"coherence measures, including NPMI-based variants, are reviewed by Röder et al. {cite('roder2015')}.")
    para(doc,
         "**Evaluation methodology.** Out-of-sample, rolling-origin evaluation is standard practice for "
         f"time-ordered forecasting problems {cite('tashman2000')}. Bootstrap methods "
         f"{cite('efron1993')}, with hypothesis tests that resample under the null hypothesis "
         f"{cite('hall1991')}, quantify uncertainty; Holm's procedure {cite('holm1979')} controls the "
         "family-wise error rate across multiple tests; and NDCG "
         f"{cite('jarvelin2002')} evaluates graded rankings. The learned models are standard methods "
         f"{cite('breiman2001', 'friedman2001')} implemented in scikit-learn {cite('pedregosa2011')}.")

    # ---------------- 4 Dataset
    heading(doc, "4. Dataset Description")
    para(doc,
         f"Data were obtained from OpenAlex {cite('priem2022')}, an open bibliographic index whose metadata "
         f"are released under CC0, on {N('access_date')}. The population is all works whose OpenAlex primary "
         "topic lies in the subfield Artificial Intelligence (1702), written in English, with an abstract, "
         "of type article, preprint or conference paper, published 2013–2025. For each year a seeded "
         "random sample of 5 % of the matching works was drawn; a constant sampling fraction makes sampled "
         "topic shares unbiased estimates of population shares (Table 1).")
    table(doc, "Dataset summary.", ["Property", "Value"], [
        ["Source / access date", f"OpenAlex works API / {N('access_date')}"],
        ["Population (2013–2025)", f"{N('pop_total')} works ({N('pop_2013')} in 2013; {N('pop_2025')} in 2025)"],
        ["Sampling", f"{int(val('sample_fraction')*100)} % per year, seed = 42 + year; {N('retrieved')} records retrieved"],
        ["After cleaning", f"{N('clean_clean_records')} papers"],
        ["Missing DOI / 1 January dates", f"{N('missing_doi_pct', 2)} % / {N('jan1_pct', 2)} % (yearly granularity used)"],
        ["Fields used", "title, abstract, publication year, type, OpenAlex primary topic (reference only)"],
    ], widths=[4.5, 12.0])

    # ---------------- 5 Preprocessing & topics
    heading(doc, "5. Data Preprocessing and Topic Modelling")
    para(doc,
         "Abstracts were reconstructed from OpenAlex's inverted index and HTML entities and whitespace were "
         f"normalised. Records were removed for a missing title ({N('clean_missing_title')}), boilerplate "
         f"abstracts ({N('clean_boilerplate_abstract')}), abstracts shorter than 30 words "
         f"({N('clean_abstract_too_short')}) or longer than 1,000 words ({N('clean_abstract_too_long')}), "
         f"and duplicate normalised titles ({N('clean_duplicate_title')}), leaving "
         f"{N('clean_clean_records')} of {N('clean_raw_records')} records.")
    para(doc,
         "Each paper's title and abstract were embedded with the sentence-transformers model "
         f"*all-MiniLM-L6-v2* (384 dimensions, L2-normalised; inputs truncated at 256 word pieces) "
         f"{cite('reimers2019', 'wangw2020')}. Topics were obtained with K-Means {cite('lloyd1982')} on "
         f"the embeddings. To avoid leakage into the evaluation period, the clustering was fitted only on "
         f"the {N('fit_papers')} papers published up to 2021; papers from 2022–2025 were assigned to the "
         "nearest existing centroid. Topics were described automatically by their top class-based TF-IDF "
         "keywords; no manual relabelling was applied.")
    para(doc,
         f"The number of topics was set to *k* = 60 after a sweep over *k* ∈ {{20, 30, 40, 60, 80}}, in which "
         f"mean NPMI coherence of the top-10 keywords was highest at *k* = 60 ({N('ksweep_npmi_60')}, versus "
         f"{N('ksweep_npmi_20')}, {N('ksweep_npmi_30')}, {N('ksweep_npmi_40')} and {N('ksweep_npmi_80')} for "
         "20, 30, 40 and 80). Table 2 compares the embedding representation with two lexical baselines at "
         "*k* = 60. Embedding clusters agree most with OpenAlex's own topic labels, but coherence is "
         "essentially tied with LSA and LSA clusters are more stable across random seeds. OpenAlex labels "
         "are themselves produced by a model and are used only as a reference. Resulting topics contain "
         f"{N('topic_size_min')}–{N('topic_size_max')} papers; per-topic seed stability (best-match Jaccard "
         f"overlap) ranges from {N('jaccard_min', 2)} to {N('jaccard_max', 2)} (mean {N('jaccard_mean', 2)}). "
         f"The median topic-year cell contains {N('ty_median', 0)} sampled papers and "
         f"{N('ty_lt10_pct', 1)} % of cells contain fewer than 10.")
    rows = []
    for m, name in (("embedding", "Sentence embeddings (MiniLM)"), ("lsa", "LSA (TF-IDF + SVD)"),
                    ("tfidf", "TF-IDF")):
        rows.append([name, N(f"h1_{m}_npmi"), N(f"h1_{m}_nmi_vs_openalex"), N(f"h1_{m}_ari_vs_openalex"),
                     N(f"h1_{m}_stability_ari", 2)])
    table(doc, "Topic representations compared at k = 60 (K-Means fitted on papers ≤ 2021).",
          ["Representation", "NPMI", "NMI vs OpenAlex", "ARI vs OpenAlex", "Seed stability (ARI)"],
          rows, widths=[5.0, 2.4, 3.0, 3.0, 3.2],
          note="Source: results/tables/cluster_method_comparison.csv (original ResearchPulse pipeline).")

    # ---------------- 6 Methodology & features
    heading(doc, "6. Methodology and Feature Engineering")
    para(doc,
         "Let *c*ᵢ,ₜ be the number of sampled papers assigned to topic *i* in year *t* and *N*ₜ the number of "
         "sampled papers in year *t*. Shares are used rather than counts because the field grows almost "
         f"five-fold over the period ({N('pop_2013')} to {N('pop_2025')} works). The growth from origin *t* "
         "to *t*+1 is the smoothed log share change")
    equation(doc, "sᵢ,ₜ = cᵢ,ₜ / Nₜ ,    gᵢ,ₜ = ln(sᵢ,ₜ₊₁ + 0.5/Nₜ₊₁) − ln(sᵢ,ₜ + 0.5/Nₜ).")
    para(doc,
         "**Operational definition of an emerging topic.** Let *r*ᵢ,ₜ be the rank of *g*ᵢ,ₜ among the 60 "
         "topics of origin year *t* (ties broken by topic identifier). A topic is labelled emerging if its "
         "growth is positive and in the top quartile of its own year:")
    equation(doc, "yᵢ,ₜ = 1[ gᵢ,ₜ > 0  ∧  rᵢ,ₜ ≤ 15 ].")
    para(doc,
         "The quartile is computed within each year only. In this dataset the positive-growth condition "
         f"never changes a label, because the 75th percentile of growth is positive in every year (minimum "
         f"{N('q75_min')} in {N('q75_min_year', plain=True)}); hence exactly 15 of 60 topics (25 %) are positive in every "
         "year. A secondary label, *y*ˢʰᵃʳᵉ²⁰ = 1[*s*ᵢ,ₜ₊₁/*s*ᵢ,ₜ − 1 ≥ 0.20], is used only in a "
         "sensitivity analysis.")
    para(doc,
         "**Features.** All features for origin *t* use data from years ≤ *t* only (Table 3). The temporal "
         "set *T* contains 12 count-based features; the temporal-plus-semantic set *TS* adds three "
         "embedding-derived features. A fourth semantic feature, the diversity of OpenAlex topic labels "
         "within a topic-year, was excluded from the primary analysis because those labels are assigned "
         "retrospectively by OpenAlex's current classifier and would not have been available at the end of "
         "year *t*. Before the experiment, the 12 temporal features and the neighbour feature were "
         "recomputed independently from the saved counts using only years ≤ *t* and matched the saved "
         "feature table exactly; novelty and cohesion could only be checked against their source code "
         "because the paper embeddings are not stored in the repository.")
    table(doc, "Feature sets (values at origin year t; ℓ denotes smoothed log share).",
          ["Set", "Features", "Data used"], [
              ["T (12)", "log count, log share, 1- and 2-year count growth, 1- and 2-year share growth, "
                         "3-year mean share growth, acceleration, 3-year volatility, current share vs. mean "
                         "of all earlier shares, log cumulative count, topic age", "years ≤ t"],
              ["TS (+3)", "novelty: 1 − cosine(mean embedding of year-t papers, embeddings of the topic's "
                          "earlier papers); cohesion: norm of the mean unit embedding of year-t papers; "
                          "neighbour growth: mean 1-year share growth of the 5 nearest topics (centroid cosine)",
               "years ≤ t; centroids fitted ≤ 2021"],
          ], widths=[2.0, 11.0, 3.5])

    # ---------------- 7 Experimental design
    heading(doc, "7. Experimental Design")
    para(doc,
         f"**Pre-specified protocol.** The evaluation followed Protocol {N('protocol_version')} "
         "(experiments/classification/PROTOCOL.md), which fixed labels, feature sets, models, "
         "hyper-parameters, the threshold-selection rule, metrics, the nine primary comparisons and the "
         "statistical decision rules before any result was produced. Hyper-parameters were not tuned.")
    para(doc,
         f"**Rolling-origin evaluation** {cite('tashman2000')}. Each row is a (topic, origin year) pair "
         "with labels for origins 2015–2024 (600 rows). For each held-out origin *t* ∈ {2021, …, 2024}, "
         "models are trained on all origins *s* with 2015 ≤ *s* ≤ *t* − 1, whose labels are observed by the "
         "end of year *t*, giving 360, 420, 480 and 540 training rows; the 60 topics of origin *t* are "
         "scored. All methods use identical held-out rows. The topic model, fitted on papers up to 2021, "
         "uses no information after any test origin.")
    para(doc,
         "**Decision rules.** (a) *Top-15 rule (primary):* the 15 highest-scoring topics of each test year "
         "are predicted positive. Because exactly 15 topics are positive, precision, recall and F1 under "
         "this rule are identical and equal to P@15; they are reported once. (b) *Threshold rule "
         "(secondary):* a probability or score threshold τ is selected without the test year. For test year "
         "*t*, models are refitted on origins before each validation year *v* ∈ {*t*−3, *t*−2, *t*−1} and "
         "score year *v*; τ maximises F1 on the pooled validation predictions, with ties resolved towards "
         "the validation prevalence and then the larger τ. The model is then refitted on all origins up to "
         "*t*−1 and τ is applied to year *t*.")
    para(doc,
         f"**Leakage controls and integrity.** {N('tests_passed')} {TESTS_PHRASE} were run and passed before "
         "results were produced. They check label construction, admissible training rows, that perturbing "
         "the held-out year or any later year leaves thresholds and predictions bit-identical, that "
         "preprocessing statistics are fitted on training rows only, and all metric and statistical "
         "procedures against hand-computed cases. Input files were verified by SHA-256 hash, and the run "
         f"confirmed that no file outside its output directory changed ({N('repo_changes')} changes). "
         f"The run used Python {N('python_version')} and scikit-learn {N('sklearn_version')} with fixed "
         "random seeds (models 42; bootstrap 42 with B = 10,000).")

    # ---------------- 8 Models & baselines
    heading(doc, "8. Models and Baselines")
    table(doc, "Methods evaluated in the primary analysis (each learned model with feature sets T and TS).",
          ["Method", "Type", "Score used for ranking", "Notes"], [
              ["Logistic Regression (LR)", "classifier", "P(emerging)", "L2, C = 1, standardised inputs"],
              ["Random Forest (RF)", "classifier", "P(emerging)", f"300 trees, min. leaf 5 {cite('breiman2001')}"],
              ["Hist. Gradient Boosting (HGB)", "classifier", "P(emerging)", f"depth 3, 200 iterations {cite('friedman2001')}"],
              ["Ridge / RFReg / HGBReg", "regressor", "predicted growth g", "trained on g; ranks topics"],
              ["Trend3", "baseline", "mean 1-year share growth over 3 years", "trend extrapolation"],
              ["Persistence", "baseline", "last 1-year share growth", "top-15 = last year's labels"],
              ["Count rank", "baseline", "log count", "size heuristic"],
              ["Emergence Score", "baseline", "weighted percentile score", "existing project heuristic"],
              ["ES share change", "baseline", "recent vs. earlier share", "Emergence Score component"],
              ["Majority", "baseline", "—", "predicts no topic as emerging"],
          ], widths=[4.2, 2.0, 4.6, 5.7],
          note="Learned models use median imputation fitted on the training fold. Proposed sequence models "
               "(STT, EmergeDETR, LSTM, DLinear, TFT) were not implemented or evaluated in this study.")

    # ---------------- 9 Metrics & statistics
    heading(doc, "9. Evaluation Metrics and Statistical Testing")
    para(doc,
         "**Metrics.** For each test year: Precision@K and Recall@K (K = 5, 10, 15), NDCG@K with binary "
         f"relevance {cite('jarvelin2002')}, ROC-AUC, Spearman correlation between score and realised "
         "growth, threshold-rule accuracy, precision, recall and F1 with confusion matrices, and for "
         "regression rankers MAE, MSE, RMSE and R² on *g*. Metrics are computed per year and summarised "
         "by mean, standard deviation and range over the four years.")
    equation(doc, "P@K = (1/K) Σ_{i ∈ TopK(score)} yᵢ ,     NDCG@K = DCG@K / IDCG@K,  DCG@K = Σⱼ₌₁ᴷ rel₍ⱼ₎ / log₂(j+1).")
    para(doc,
         "**Test against random ranking.** For method *m*, *H* is the total number of true positives among "
         "its top-15 selections over the four years. Under random selection, hits in each year follow a "
         "Hypergeometric(60, 15, 15) distribution; the exact null distribution of *H* is the four-fold "
         "convolution, with E[*H*] = 15. The one-sided p-value P(*H* ≥ *H*ₘ) is a screening test, not "
         "adjusted for multiplicity.")
    para(doc,
         "**Primary comparisons.** Nine comparisons were pre-specified: each of LR, RF and HGB with *TS* "
         "against Trend3 (C1–C3) and against Persistence (C4–C6), and each model with *TS* against the same "
         "model with *T* (C7–C9). With *h*ᵐᵢ,ᵧ = 1 if topic *i* is in method *m*'s top 15 and emerging in "
         f"year *y*, the paired topic bootstrap {cite('efron1993')} uses")
    equation(doc, "dᵢ = Σᵧ (hᴬᵢ,ᵧ − hᴮᵢ,ᵧ),   Δ = (1/60) Σᵢ dᵢ,   p = (1 + #{b : |Δ*_b − Δ| ≥ |Δ|}) / (B + 1),")
    para(doc,
         "where the replicate Δ⁽ᵇ⁾ is recomputed from 60 topics resampled with replacement (B = 10,000, shared indices "
         "across comparisons), each topic carrying all four of its years. The p-value is two-sided and "
         f"null-centred {cite('hall1991')}; 95 % percentile intervals are reported unadjusted. Holm's "
         f"step-down procedure {cite('holm1979')} is applied to the nine p-values: with ordered p-values "
         "*p*₍₁₎ ≤ … ≤ *p*₍₉₎, *p̃*₍ⱼ₎ = maxₖ≤ⱼ min(1, (10 − *k*)·*p*₍ₖ₎). A pre-specified robustness criterion "
         "additionally requires the better method to win in at least 3 of the 4 test years. An improvement is "
         "called *supported* only if Δ > 0, *p̃* ≤ 0.05 and the robustness criterion holds.")
    para(doc,
         "**Scope of inference.** The bootstrap resamples topics, not years. All p-values and intervals are "
         "therefore conditional on the four held-out years (2021–2024), which may be temporally dependent; "
         "they are not evidence of performance in other years. Sensitivity analyses and secondary metrics "
         "are exploratory and report raw p-values only.")

    # ---------------- 10 Results
    heading(doc, "10. Results")
    heading(doc, "10.1 Comparison with random ranking and overall performance", 2)
    rows = []
    for m in LEARNED + BASELINES:
        rows.append([m, N(f"agg_{m}_P@5_mean", 2), N(f"agg_{m}_P@10_mean", 3),
                     f"{N(f'agg_{m}_P@15_mean')} ({N(f'agg_{m}_P@15_std')})",
                     N(f"agg_{m}_NDCG@15_mean"), N(f"agg_{m}_roc_auc_mean"),
                     N(f"agg_{m}_thr_f1_mean"),
                     f"{N(f'null_H_{m}')} ({NP(f'null_p_{m}')})"])
    rows.sort(key=lambda r: -float(r[3].split()[0]))
    table(doc, "Mean performance over the four held-out years (2021–2024); sorted by mean P@15.",
          ["Method", "P@5", "P@10", "P@15 (SD)", "NDCG@15", "ROC-AUC", "Thr. F1", "Hits/60 (p vs random)"],
          rows, widths=[2.8, 1.3, 1.4, 2.2, 1.8, 1.8, 1.6, 3.4], size=8,
          note="Hits = number of truly emerging topics among the 60 topics a method selects over the four "
               "test years (15 per year). Random ranking is expected to give 3.75 hits per year "
               "(15 × 15/60), i.e. 15 of 60, and P@K = 0.250. Top-15 precision = recall = F1 = P@15. "
               "p vs random: exact one-sided test (screening, unadjusted). Source: primary/metrics_aggregate.csv, "
               "primary/random_null.json; hits recounted from primary/predictions.parquet.")
    hl, hh = RNG([f"recount_hits_{m}" for m in LEARNED], plain=True)
    N("null_per_year_expect", 2); N("null_selections_total"); N("null_mean", 0)
    para(doc,
         "Over the four test years each method selects "
         f"{N('null_selections_total')} topics (15 per year). All twelve learned models placed between "
         f"{hl} and {hh} truly emerging topics among these {N('null_selections_total')} selections, whereas random "
         f"ranking is expected to place {N('null_mean', 0)} ({N('null_per_year_expect', 2)} per year); "
         f"the exact one-sided p-values range from {NP('null_p_LR[T]')} to {NP('null_p_HGB[TS]')}. The "
         "highest mean P@15 was obtained by two temporal-only models, LR[T] and RFReg[T] "
         f"({N('agg_LR[T]_P@15_mean')}); this ranking is descriptive and was not part of the pre-specified "
         "tests. Trend3, the Emergence Score and count ranking were not distinguishable from random "
         f"ranking (one-sided p = {NP('null_p_Trend3')}, {NP('null_p_EmergenceScore')} and "
         f"{NP('null_p_CountRank')}). Persistence scored below the random expectation (P@15 "
         f"{N('agg_Persistence_P@15_mean')}, ROC-AUC {N('agg_Persistence_roc_auc_mean')}, Spearman correlation "
         f"with growth {N('agg_Persistence_spearman_g_mean')}), although this deficit is itself compatible "
         f"with chance (lower-tail probability P(H ≤ {N('null_H_Persistence')}) = "
         f"{N('null_lower_persistence', 3)}). Under the top-15 rule, accuracy for the best models "
         f"({N('agg_LR[T]_top15_accuracy_mean')}) equals that of predicting no topic as emerging.")

    heading(doc, "10.2 Pre-specified primary comparisons", 2)
    rows = []
    names = {"C1": ("LR[TS]", "Trend3"), "C2": ("RF[TS]", "Trend3"), "C3": ("HGB[TS]", "Trend3"),
             "C4": ("LR[TS]", "Persistence"), "C5": ("RF[TS]", "Persistence"),
             "C6": ("HGB[TS]", "Persistence"), "C7": ("LR[TS]", "LR[T]"), "C8": ("RF[TS]", "RF[T]"),
             "C9": ("HGB[TS]", "HGB[T]")}
    outcome = {"supported_improvement_A": "**Supported improvement**",
               "robust_not_significant_A": "A higher in ≥ 3 years; not significant",
               "no_supported_difference": "No supported difference",
               "significant_not_robust_A": "Significant; not robust",
               "significant_not_robust_B": "B significant; not robust",
               "supported_advantage_B": "Supported advantage of B"}
    for cid, (a, b) in names.items():
        rows.append([cid, f"{a} vs {b}", N(f"{cid}_delta", 3, signed=True),
                     f"[{N(f'{cid}_ci_low_unadjusted', 3, signed=True)}, {N(f'{cid}_ci_high_unadjusted', 3, signed=True)}]",
                     NP(f"{cid}_p_raw"), NP(f"{cid}_p_holm"),
                     f"{int(val(f'{cid}_W'))} / {int(val(f'{cid}_L'))}",
                     outcome[val(f"{cid}_outcome")]])
        N(f"{cid}_W", 0); N(f"{cid}_L", 0)
    table(doc, "The nine pre-specified comparisons (metric: mean P@15 over 2021–2024; Δ = A − B).",
          ["ID", "A vs B", "Δ", "95 % CI (unadj.)", "raw p", "Holm p", "Wins A/B", "Outcome"],
          rows, widths=[0.9, 3.4, 1.4, 2.9, 1.4, 1.4, 1.4, 3.7], size=8,
          note="Intervals are unadjusted topic-bootstrap percentile intervals; only p-values are Holm-adjusted. "
               "All inferences are conditional on the four held-out test years (2021–2024), which may be "
               "temporally dependent. Source: primary/comparisons.csv.")
    para(doc,
         f"Only C5 met the pre-specified criteria: RF[TS] exceeded Persistence by {N('C5_delta')} in mean "
         f"P@15 (Holm-adjusted p = {NP('C5_p_holm')}), and did so in all four years. LR[TS] versus Persistence "
         f"(C4) had a raw p-value of {NP('C4_p_raw')} but a Holm-adjusted p of {NP('C4_p_holm')} and is "
         "therefore not a supported improvement. Against Trend3, LR[TS] and RF[TS] were higher in all four "
         f"years (Δ = {N('C1_delta', 3, signed=True)} and {N('C2_delta', 3, signed=True)}) but the "
         f"Holm-adjusted p-values ({NP('C1_p_holm')} and {NP('C2_p_holm')}) do not support an improvement. "
         "Adding semantic features did not help: all three TS-versus-T differences were zero or negative "
         f"({N('C7_delta', 3, signed=True)}, {N('C8_delta', 3, signed=True)}, {N('C9_delta', 3, signed=True)}), "
         "none significant.")

    heading(doc, "10.3 Variation across years", 2)
    sel = ["LR[T]", "RF[T]", "LR[TS]", "RF[TS]", "HGB[TS]", "Trend3", "EmergenceScore", "Persistence"]
    table(doc, "P@15 by held-out year for selected methods.",
          ["Method", "2021", "2022", "2023", "2024"],
          [[m] + [N(f"py_{m}_{y}") for y in (2021, 2022, 2023, 2024)] for m in sel],
          widths=[3.5, 2.2, 2.2, 2.2, 2.2],
          note="Source: primary/metrics_per_year.csv.")
    para(doc,
         "Year-to-year variation is of the same order as the differences between methods; for example, the "
         f"P@15 of RF[TS] ranged from {N('agg_RF[TS]_P@15_min')} to {N('agg_RF[TS]_P@15_max')} and that of "
         f"HGBReg[T] from {N('agg_HGBReg[T]_P@15_min')} to {N('agg_HGBReg[T]_P@15_max')}.")

    heading(doc, "10.4 Regression rankers", 2)
    para(doc,
         f"Pooled over the 240 held-out rows, the best regression ranker (Ridge[TS]) reached MAE "
         f"{N('agg_Ridge[TS]_pooled_mae', 4)} and R² {N('agg_Ridge[TS]_pooled_r2')}, compared with "
         f"{N('agg_no_change(regression)_pooled_mae', 4)} and {N('agg_no_change(regression)_pooled_r2')} for "
         f"the no-change forecast and {N('agg_trend3(regression)_pooled_mae', 4)} and "
         f"{N('agg_trend3(regression)_pooled_r2')} for Trend3. Most of the variance in next-year growth "
         "therefore remains unexplained.")

    heading(doc, "10.5 Exploratory and sensitivity analyses", 2)
    pos = val("S1_pos")
    USED.setdefault("S1_pos", set()).add(", ".join(str(pos[k]) for k in sorted(pos)))
    d_lo, d_hi = RNG(["S1_C1_delta", "S1_C2_delta", "S1_C3_delta"], signed=True)
    p_lo, p_hi = RNG(["S1_C1_p_raw", "S1_C2_p_raw", "S1_C3_p_raw"], p=True)
    t_lo, t_hi = RNG(["S1_C7_delta", "S1_C8_delta", "S1_C9_delta"], signed=True)
    table(doc, "Sensitivity analyses (exploratory; raw p-values, not Holm-adjusted).",
          ["Analysis", "Change", "Main observation"], [
              ["S1", "share-based 20 % growth label (positives per year: " + ", ".join(str(pos[k]) for k in sorted(pos)) + ")",
               f"TS models above Trend3 by {d_lo} to {d_hi} in P@15 (raw p {p_lo} to {p_hi}); "
               f"TS vs T differences {t_lo} to {t_hi}"],
              ["S2", "adds OpenAlex-label diversity", f"no gain; HGB[TS+oa] vs HGB[T]: Δ "
               f"{N('S2_C9[TS+oa]_delta', 3, signed=True)} (raw p {NP('S2_C9[TS+oa]_p_raw')})"],
              ["S3", "excludes test year 2024", f"same pattern; HGB[TS] below HGB[T] in all 3 years "
               f"(Δ {N('S3_C9_delta', 3, signed=True)}, raw p {NP('S3_C9_p_raw')})"],
              ["S4", "RF over seeds 0–9", f"RF[TS] P@15 mean {N('S4_RF[TS]_over_seeds_mean')} "
               f"(range {N('S4_RF[TS]_over_seeds_min')}–{N('S4_RF[TS]_over_seeds_max')}); RF[T] mean "
               f"{N('S4_RF[T]_over_seeds_mean')}"],
              ["S5", "label stability (1,000 resamples)", f"positive retention {N('S5_poisson_retain')} "
               f"(Poisson), {N('S5_multinomial_retain')} (multinomial); label agreement {N('S5_poisson_agree')}"],
          ], widths=[1.3, 5.0, 10.2], size=8)
    para(doc,
         "Two exploratory observations qualify the primary result. First, the seed-42 value used for RF[TS] "
         f"in the primary analysis ({N('agg_RF[TS]_P@15_mean')}) lies above all ten other seeds "
         f"(maximum {N('S4_RF[TS]_over_seeds_max')}); the direction of C5 holds for every seed, but its effect "
         "size was obtained at the favourable end of the seed distribution. Second, when labels are "
         "recomputed from resampled counts, only "
         f"{round(val('S5_poisson_retain')*100)} % of emerging labels are retained on average (per-topic "
         f"retention from {N('S5_poisson_qmin')} to 1.000, median {N('S5_poisson_qmed')}), so roughly one "
         "third of the labels that models are scored against reflect sampling noise of the 5 % sample.")

    # ---------------- 11 Discussion
    heading(doc, "11. Discussion")
    para(doc,
         "**What the evidence supports.** Over the four held-out years taken together, every learned model "
         "using backward-looking features identified top-quartile growers more often than random ranking, "
         "although not every model did so in every year. This is a weak but recurring signal. The only comparison that met the pre-specified criteria is against "
         "Persistence, a baseline that ranks topics by last year's growth and scored below the random "
         "expectation. Its poor performance is consistent with mean reversion: topics with a large sampled "
         "increase in one year tend not to repeat it, which is what would be expected if much of the "
         "year-to-year variation is sampling noise. An earlier analysis in the same project estimated that "
         f"about {round(val('noise_share')*100)} % of the variance of next-year share growth is Poisson "
         "sampling noise; the label-stability analysis here points in the same direction. Beating "
         "Persistence should therefore be read as evidence that models learned to discount noisy "
         "short-term changes, not as evidence of early detection.")
    para(doc,
         "**What it does not support.** No learned model was shown to improve on simple three-year trend "
         "extrapolation after correction for multiple comparisons, even though two models were higher in "
         "every year. With only four test years the study has limited power, so this is an inconclusive "
         "result rather than evidence of equivalence. The semantic features — novelty, cohesion and "
         "neighbour growth — did not improve any model, and the point estimates favour the temporal-only "
         "versions. This mirrors an earlier finding of the project that semantic embeddings helped to "
         "*define* coherent topics (Table 2) but not to *forecast* their growth. A plausible contributing "
         "factor is that novelty and cohesion are computed from few papers per topic-year and therefore "
         "partly reflect topic size rather than content.")
    para(doc,
         "**Frozen topics and paradigm shifts.** Fitting topics on papers up to 2021 prevents leakage but "
         "cannot represent directions that appear later. Mentions of large language models rose from "
         f"{N('llm_2021', 2)} % of sampled papers in 2021 to {N('llm_2025', 1)} % in 2025; under a frozen "
         "topic model such papers are absorbed into older topics, which limits what any model in this "
         "design can detect.")

    # ---------------- 12 Limitations
    heading(doc, "12. Limitations")
    for t in [
        "**Four held-out years.** All conclusions rest on 2021–2024; consecutive years share topics, "
        "field-wide shocks and one frozen topic model, and are not assumed to be independent.",
        "**Conditional inference.** The topic bootstrap treats the four years as fixed; its intervals and "
        "p-values do not quantify generalisation to other years. The 3-of-4-years criterion is a robustness "
        "check, not a statistical test.",
        "**Sampling noise and label uncertainty.** Counts come from a 5 % sample; about one third of "
        "positive labels change under resampling, and top-15 accuracy of the best models equals that of the "
        "all-negative rule.",
        "**Lead time not measured.** The experiment evaluates one-year-ahead identification of "
        "top-quartile growth; it does not measure how early emergence can be detected.",
        "**Retrospective data.** Counts are an OpenAlex snapshot from December 2026 filtered by OpenAlex's "
        "current classification; real-time (as-of) data were not available. Counts for 2025 may still be "
        "incomplete (sensitivity S3 gives the same conclusions without 2024).",
        "**Topic model.** Topics were fitted on papers up to 2021, which is look-ahead for training origins "
        "2015–2020 (not for test origins); the number of topics was chosen using texts from all years; "
        "K-Means solutions vary across seeds; the encoder was trained on data that may post-date early "
        "training years; embeddings truncate long abstracts.",
        "**Semantic features** are few, size-confounded and computed from small samples per topic-year; "
        "the conclusions concern these features, not semantic information in general.",
        "**Scope.** One subfield, English-language works with abstracts, and publication counts as a proxy "
        "for emergence; citations, collaboration and other attributes of emergence were not used.",
    ]:
        bullet(doc, t)

    # ---------------- 13 Future work
    heading(doc, "13. Future Work")
    para(doc,
         "Several extensions would address the limitations above; none has been implemented. (i) Larger "
         "samples or full-population counts to reduce sampling noise; the repository already contains an "
         "independent second 5 % sample that could serve as a replication set. (ii) Dynamic topic models "
         f"{cite('blei2006')} or periodic re-fitting with topic matching, so that new directions receive "
         "their own topics. (iii) Evaluation of detection lead time and more held-out years. "
         f"(iv) Domain-specific embeddings such as SPECTER {cite('cohan2020')}. (v) Sequence models were "
         "proposed for a later phase — a Semantic-Temporal Transformer (STT) as the primary architecture "
         "and EmergeDETR, a DETR-inspired set-prediction model "
         f"{cite('carion2020')}, as a controlled ablation, with LSTM {cite('hochreiter1997')}, DLinear "
         f"{cite('zeng2023')} and a compact Temporal Fusion Transformer {cite('lim2021')} as further "
         "comparisons. With 60 topic series and at most ten training origins, such models would need very "
         "small parameter budgets and multi-seed evaluation, and would be judged against the same baselines "
         "and pre-specified criteria.")

    # ---------------- 14 Conclusion
    heading(doc, "14. Conclusion")
    para(doc,
         "In a carefully controlled, pre-specified evaluation on four held-out years, models built on "
         "backward-looking publication and embedding features identified next-year emerging AI topics more "
         "often than random ranking, but they did not reliably outperform simple trend extrapolation, and "
         "semantic features added no measurable value. The single supported improvement was over a "
         "persistence baseline that itself performed below chance. Within this setting, therefore, semantic "
         "information helped to define research topics but did not improve the one-year-ahead identification "
         "of emerging topics; detection lead time was not measured. The main "
         "obstacles identified are sampling noise in a 5 % sample, label instability, a frozen topic "
         "model and a short evaluation horizon; addressing these is a prerequisite for testing more complex "
         "models.")

    # ---------------- statements
    heading(doc, "Author Contributions and Use of AI Tools")
    para(doc,
         "The student defined the research question and data source and directed the project. Implementation "
         "relied substantially on AI coding assistance (Claude). For the experiment reported, the student "
         "reviewed and approved the evaluation protocol before results were generated, participated in selecting "
         "design options, and requested statistical and methodological corrections. "
         "In more detail: the AI assistant (Anthropic's Claude, used through Claude Code) audited the "
         "repository, drafted the evaluation protocol, implemented the experiment code and tests, executed the "
         "approved run and drafted this manuscript. The design options selected by the student included the "
         "share-based 20 % sensitivity label, binary-relevance NDCG and the exclusion of OpenAlex-derived "
         "features from the primary analysis; the corrections requested by the student included applying Holm "
         "correction to p-values rather than intervals, an exact random-ranking null distribution, an explicit "
         "threshold-selection algorithm, a feature-availability audit, removal of an indefensible noise-ceiling "
         "comparison and wording that does not assume independent test years. The student's individual "
         "contributions to the original data pipeline, dashboard and analysis are not fully established by the "
         "project's Git history, which consists of a single initial commit, and are therefore not itemised here.")
    heading(doc, "Data and Code Availability")
    para(doc,
         f"OpenAlex metadata are available under CC0. The public project repository, {REPO_URL} (main "
         "branch), contains the original pipeline and its outputs, the derived topic-year files used in this "
         "paper (results/dashboard/), the Phase 1 experiment in experiments/classification/ (protocol, code, "
         "the 78 tests and the complete outputs of the reported run) and the sources and fact-check of this "
         "paper (paper_submission/). The Phase 1 analyses use only these committed derived files, whose "
         "SHA-256 hashes are verified when the experiment runs. Not all data are included: the raw OpenAlex "
         "records of the analysed sample and the paper embeddings are not in the repository, and because "
         "OpenAlex changes over time a re-collection yields a different snapshot, so the upstream cleaning, "
         "embedding and topic-modelling stages (including the novelty and cohesion features) cannot be "
         "independently regenerated in identical form. A 214 MB raw file of a second, independent 5 % "
         "sample is also not included (only its collection log is); it was not used in any reported result. "
         "Interactive dashboard: "
         "https://researchpulse-ai-trends-bedelyfbzkz6olpcxkgu4k.streamlit.app/; when checked on "
         f"{AVAILABILITY_CHECK_DATE}, it redirected anonymous visitors to a Streamlit sign-in page, so "
         "public access could not be confirmed. "
         f"The Phase 1 run directory ({RUN.split('/')[-1]}) contains all predictions, metrics, statistical "
         f"comparisons and a reproducibility manifest (protocol hash {val('protocol_sha')[:12]}…).",
         align=WD_ALIGN_PARAGRAPH.LEFT)

    # ---------------- references
    heading(doc, "References")
    missing = set(REFS) - CITED
    if missing:
        raise SystemExit(f"uncited references: {missing}")
    for k in ORDER:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_runs(p, f"[{NUM[k]}] " + REFS[k], size=9)
    return doc


# ============================================================================ professor summary
def build_summary():
    global BODY_SIZE
    BODY_SIZE = 9.5
    doc = new_document()
    sec = doc.sections[0]
    sec.top_margin, sec.bottom_margin = Cm(1.4), Cm(1.3)
    sec.left_margin = sec.right_margin = Cm(1.8)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("ResearchPulse — One-page summary for the supervising professor")
    r.bold = True; r.font.size = Pt(13); r.font.name = BODY_FONT
    para(doc, "Student: Palak Aitwani · Bennett University, Greater Noida, Uttar Pradesh, India · "
              "Faculty guide: Dr. Anurag Choubey · Prepared December 2026",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=9, space_after=1)
    para(doc, f"Accompanies the working paper “{TITLE}” (not peer-reviewed, not published)",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=8.5, italic=True, space_after=5)

    def block(title, text_or_bullets):
        heading(doc, title, 1).runs[0].font.size = Pt(10.5)
        if isinstance(text_or_bullets, str):
            para(doc, text_or_bullets, space_after=3)
        else:
            for b in text_or_bullets:
                bullet(doc, b)

    block("Research question", RESEARCH_QUESTION)
    block("What was done", [
        f"Seeded {int(val('sample_fraction')*100)} % per-year random sample of OpenAlex AI-subfield works "
        f"({N('clean_clean_records')} papers, 2013–2025); 60 topics from K-Means on MiniLM sentence embeddings, "
        "fitted on papers up to 2021 only.",
        "Emerging = positive and top-quartile next-year share growth (15 of 60 topics per year).",
        "Pre-specified protocol: rolling-origin evaluation on 2021–2024; logistic regression, random forest, "
        "gradient boosting and regression rankers with temporal vs. temporal+semantic features; trend, "
        "persistence and heuristic baselines; exact random-ranking null; topic bootstrap with Holm correction "
        f"over nine pre-specified comparisons; {N('tests_passed')} {TESTS_PHRASE}.",
    ])
    block("Student's role and AI assistance",
          "The student defined the research question and data source and directed the project. Implementation "
          "relied substantially on AI coding assistance (Claude). For the experiment reported, the student "
          "reviewed and approved the evaluation protocol before results were generated, participated in "
          "selecting design options, and requested statistical and methodological corrections. The student's "
          "individual contributions to the original pipeline are not fully established by the project's Git "
          "history (a single initial commit).")
    hl, hh = RNG([f"recount_hits_{m}" for m in LEARNED], plain=True)
    block("Key findings", [
        f"Over the four test years each model selects {N('null_selections_total')} topics (its top 15 in "
        f"each year). The twelve learned models placed {hl}–{hh} truly emerging topics among these "
        f"selections; random ranking is expected to place {N('null_mean', 0)} "
        f"({N('null_per_year_expect', 2)} per year = 15 × 15/60). Every learned model exceeded this "
        f"(exact one-sided p from {NP('null_p_LR[T]')} to {NP('null_p_HGB[TS]')}; screening test, unadjusted).",
        "Only one of the nine pre-specified comparisons showed a statistically supported improvement after "
        f"Holm correction: RF[TS] over Persistence (ΔP@15 {N('C5_delta', 3, signed=True)}, Holm-adjusted "
        f"p = {NP('C5_p_holm')}, better in {int(val('C5_W'))} of 4 years). Persistence itself scored below the "
        f"random expectation (P@15 {N('agg_Persistence_P@15_mean')} vs. 0.250).",
        "No model significantly outperformed three-year trend extrapolation after Holm correction "
        f"(smallest Holm-adjusted p = {NP('C2_p_holm')}).",
        "Semantic features did not demonstrate an improvement over temporal-only features (all three "
        "TS-vs-T differences ≤ 0, none significant).",
        f"Label stability: on average about {round(val('S5_poisson_retain')*100)} % of emerging labels "
        f"survived resampling of the 5 % sample (retention {N('S5_poisson_retain')}).",
    ])
    N("C5_W", 0)
    block("Limitations", "Only four held-out years with possible temporal dependence; bootstrap inference is "
          "conditional on those years; heavy sampling noise; topics frozen at 2021 (cannot represent new "
          "paradigms such as LLMs); evaluates one-year-ahead identification, not lead time; retrospective "
          "OpenAlex snapshot. Proposed STT/EmergeDETR/LSTM/DLinear/TFT models are not implemented.")
    block("Potential research contribution",
          "The study contributes a controlled, leakage-aware evaluation framework for emerging research-topic "
          "prediction. Its findings show that, under the current sampling and evaluation conditions, semantic "
          "features provide no demonstrated advantage over temporal features, while even the strongest learned "
          "model fails to outperform trend extrapolation significantly. The results identify sampling "
          "stability, temporal coverage and dynamic topic representations as important priorities for future "
          "research.")
    return doc


# ============================================================================ markdown files
def write_fact_check(path: Path):
    L = ["# ResearchPulse — Fact Check", "",
         "Every number printed in `ResearchPulse_Research_Paper.docx/.pdf` and "
         "`ResearchPulse_Professor_Summary.docx` was produced from the registry in "
         "`build_scripts/facts.py`, which reads the project's saved output files directly. The table lists "
         "each value, the exact text(s) printed, and its source. Paths are relative to the repository root. "
         f"Phase 1 run directory: `{RUN}`.", "",
         "Values marked *derived* were computed from a saved file as described; nothing was typed in by hand.",
         "", "## A. Numerical results", "",
         "| # | Key | Printed as | Source file | Location | Note |", "|---|---|---|---|---|---|"]
    for i, k in enumerate(sorted(USED), 1):
        f = FACTS[k]
        L.append(f"| {i} | `{k}` | {', '.join(sorted(USED[k]))} | `{f['source']}` | {f['locator']} | "
                 f"{f['derived'] or ''} |")
    L += ["", "## B. Aggregates computed in the build script", "",
          f"* Range of mean P@15 over the 12 learned models: min {min(val(f'agg_{m}_P@15_mean') for m in LEARNED):.3f}, "
          f"max {max(val(f'agg_{m}_P@15_mean') for m in LEARNED):.3f} — from the `agg_*_P@15_mean` rows above.",
          f"* Range of hits over the 12 learned models: {min(val(f'null_H_{m}') for m in LEARNED)}–"
          f"{max(val(f'null_H_{m}') for m in LEARNED)} — from the `null_H_*` rows above.",
          f"* \"about {round(val('S5_poisson_retain')*100)} %\" = round(100 × `S5_poisson_retain`); "
          f"\"{round(val('noise_share')*100)} %\" = round(100 × `noise_share`).",
          "", "## C. Design parameters (not results)", "",
          "| Parameter | Value | Source |", "|---|---|---|",
          "| Topics k / sweep | 60 / {20,30,40,60,80} | `config.py` (N_TOPICS, K_SWEEP) |",
          "| Topic-model fit period | papers ≤ 2021 | `config.py` TOPIC_FIT_END_YEAR |",
          "| Embedding model | sentence-transformers/all-MiniLM-L6-v2 | `config.py` EMBEDDING_MODEL; `src/embeddings.py` |",
          "| Abstract length filter | 30–1,000 words | `config.py` MIN/MAX_ABSTRACT_WORDS |",
          "| Sampling seed | 42 + year | `src/data_collection.py` line 102 |",
          "| Labels, K = 15, smoothing 0.5, 20 % threshold | — | `PROTOCOL.md` §4; `experiments/classification/config.py` |",
          "| Origins 2015–2024; test 2021–2024; train rows 360/420/480/540 | — | `PROTOCOL.md` §3; test `test_folds.py::test_training_rows_are_admissible` |",
          "| Model hyper-parameters | LR C=1 (alpha=1); RF 300 trees, leaf 5, max_features 0.5; HGB depth 3, lr 0.05, 200 iter | `PROTOCOL.md` §6; `experiments/classification/config.py` |",
          "| Bootstrap B = 10,000, seed 42; MC 1,000,000 draws; label stability B = 1,000 | — | `PROTOCOL.md` §9–10; `run_manifest.json` seeds |",
          "| Threshold validation years t−3…t−1 | — | `PROTOCOL.md` §7.2 |",
          "", "## D. References", "",
          "All references were checked against an authoritative record on 2026-12-12. No reference was "
          "taken from the repository (it contains no bibliography).", "",
          "| [n] | Reference | Verified via |", "|---|---|---|"]
    for k in ORDER:
        short = REFS[k].split(").")[0] + ")"
        L.append(f"| {NUM[k]} | {short.replace('*', '')} | {REF_VERIFY[k]} |")
    L += ["", "## E. Statements that are qualitative or need the author's confirmation", "",
          "* Authorship, affiliation, and the author's personal contributions — see "
          "`ResearchPulse_Personal_Contribution_Checklist.md`.",
          "* \"An earlier analysis in the same project estimated …\" refers to the original pipeline output "
          "`results/tables/sampling_noise.json` (not part of the Phase 1 protocol).",
          "* Table 2 and the k-sweep values come from the original ResearchPulse pipeline "
          "(`results/tables/`), not from the Phase 1 run.",
          "* The descriptions of cited works summarise their main contributions at a general level; they were "
          "written from the author/title/venue records listed above and should be read as such."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_checklist(path: Path):
    L = ["# ResearchPulse — Personal Contribution Checklist", "",
         "Confirm or correct every item **before** sending the paper or summary to your professor. "
         "Items marked ⚠ appear as yellow-highlighted placeholders in the documents.", "",
         "## 1. Identity and affiliation",
         "- [x] Author name: Palak Aitwani (provided by the student, December 2026).",
         "- [x] Affiliation: Bennett University, Greater Noida, Uttar Pradesh, India.",
         "- [x] Faculty guide: Dr. Anurag Choubey — listed as *faculty guide*, not as co-author.",
         "- [ ] Optional: programme / year of study, if your professor or the fellowship application expects it.",
         "- [ ] Confirm with Dr. Choubey that he is happy to be named as faculty guide on the working paper.", "",
         "## 2. What you personally did (the repository cannot show this)",
         "The git history has a single commit (\"Initial commit: ResearchPulse ML research project\", 2026-12-02), so "
         "authorship of individual files cannot be determined. State honestly, for each item, whether you did it "
         "yourself, did it with AI assistance, or it was done by AI under your direction:",
         "- [ ] Conceiving the research question and the four hypotheses (H1–H4 in README.md).",
         "- [ ] Choosing OpenAlex, the AI subfield, the 5 % sampling design and the 2013–2025 window.",
         "- [ ] Data collection code (`src/data_collection.py`) and cleaning (`src/preprocessing.py`).",
         "- [ ] Embedding, clustering and topic-labelling code (`src/embeddings.py`, `src/clustering.py`, `src/topic_analysis.py`).",
         "- [ ] Temporal/semantic features, Emergence Score and forecasting code (`src/temporal_features.py`, `src/emergence_scoring.py`, `src/modeling.py`).",
         "- [ ] Streamlit dashboard (`app.py`) and its deployment.",
         "- [ ] Notebooks and observations (`notebooks/`), `docs/methodology.md`, `docs/limitations.md`, README.",
         "- [ ] Running the original pipeline and producing `results/` (note: only notebook 03 contains executed outputs).",
         "- [ ] Collecting the second, independent sample (`data/raw/openalex_ai_works_independent.jsonl`, 2026-12-03).",
         "- [ ] The paper and the professor summary say that your individual contributions to the original "
         "pipeline (and, in the paper, dashboard and analysis) \"are not fully established by the project's Git "
         "history\". If you can state them accurately, add them in `build_scripts/build_documents.py` and "
         "rebuild; do not claim code that was AI-generated as independently written.", "",
         "## 3. Phase 1 experiment (documented in this working session)",
         "These are recorded in the session and in `experiments/classification/PROTOCOL.md`; confirm the paper's wording is acceptable:",
         "- [ ] The AI assistant (Claude) audited the repository, drafted the protocol, wrote the experiment code and 78 tests, ran the approved experiment and drafted the paper.",
         "- [ ] You approved Protocol v3 and the run on 12 December 2026, and chose among design options (share-based 20 % label, binary NDCG, excluding `oa_diversity`, no new data).",
         "- [ ] You required the statistical corrections listed in the paper (Holm on p-values, exact random null, threshold algorithm, feature audit, removal of the noise ceiling, temporal-dependence wording, LR-parameter and S1 checks).",
         "- [ ] You have read and understood the methods well enough to explain them to your professor.", "",
         "## 4. Availability and links",
         "- [x] `experiments/classification/` and `paper_submission/` are public on the `main` branch of `palakkaitwani58/researchpulse-ai-trends` (pull request #1, merge commit 421bc90). The paper's *Data and Code Availability* paragraph states this.",
         "- [x] Data not in the repository is disclosed in the paper and README: the raw OpenAlex records of the analysed sample, the embeddings/processed files, and the 214 MB independent-sample JSONL (only its collection log is committed).",
         "- [x] Line endings of hash-checked files are pinned in `.gitattributes`; without this, Windows clones failed 2 of the 78 tests (input-hash checks).",
         "- [x] README clone instructions now point to `palakkaitwani58/researchpulse-ai-trends` (they pointed to the separate, older repository `palakkaitwani58/ResearchPulse`).",
         "- [ ] Decide what to do with the older public repository `palakkaitwani58/ResearchPulse` (last updated 2 December 2026, without the Phase 1 work): archive it or add a pointer, so reviewers do not find an outdated version.",
         f"- [ ] ⚠ Dashboard link: on {AVAILABILITY_CHECK_DATE} an anonymous visit to the app URL was still redirected (HTTP 303) to a Streamlit sign-in page (share.streamlit.io/-/auth/app). Check the app's sharing settings so your professor can open it without an account, or remove the link.",
         "- [x] The one-line UTF-8 fix to `app.py` was committed and merged (commit 7c284b4).", "",
         "## 5. Content you should be comfortable defending",
         "- [ ] The paper states that the only supported improvement is over a below-chance baseline, and that no model beat trend extrapolation.",
         "- [ ] The paper states that STT, EmergeDETR, LSTM, DLinear and TFT were **not** implemented.",
         "- [ ] The paper is labelled a working paper, not peer-reviewed.",
         "- [ ] Known output defect: the run's `README.md` was written in cp1252 (two characters display as �); results files are unaffected.",
         "- [x] README corrected to match the saved results (67 duplicate titles, not 69; only notebook 03 is saved with outputs). `notebooks/observations/01.md` still says 69 duplicate titles and was not changed.", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def set_metadata(doc, title, subject):
    cp = doc.core_properties
    cp.title = title
    cp.subject = subject
    cp.author = "Palak Aitwani"
    cp.last_modified_by = "Palak Aitwani"
    cp.keywords = ("emerging research topics; one-year-ahead identification; OpenAlex; topic modelling; "
                   "rolling-origin evaluation")
    cp.comments = ("Working paper, December 2026. Not peer-reviewed and not published. Prepared with "
                   "substantial AI assistance (Claude); see the Author Contributions section.")
    cp.category = "Working paper"
    return doc


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    set_metadata(build_paper(), TITLE, "ResearchPulse research paper (working paper)").save(
        OUT / "ResearchPulse_Research_Paper.docx")
    set_metadata(build_summary(), f"ResearchPulse — professor summary: {TITLE}",
                 "One-page summary for the faculty guide").save(OUT / "ResearchPulse_Professor_Summary.docx")
    write_fact_check(OUT / "ResearchPulse_Fact_Check.md")
    write_checklist(OUT / "ResearchPulse_Personal_Contribution_Checklist.md")
    print("facts used:", len(USED), "| references cited:", len(CITED), "/", len(REFS))
