"""Convert a .docx to .pdf with Microsoft Word (so the PDF matches the DOCX) and report pages.
Usage: python to_pdf.py <input.docx> [<output.pdf>]"""
import sys
from pathlib import Path

import win32com.client

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
word = win32com.client.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(str(src), ReadOnly=True, AddToRecentFiles=False)
    doc.Repaginate()
    pages = doc.ComputeStatistics(2)          # wdStatisticPages
    words = doc.ComputeStatistics(0)          # wdStatisticWords
    # page on which the References heading starts
    ref_page = None
    rng = doc.Content
    f = rng.Find
    if f.Execute("References"):
        ref_page = rng.Information(3)          # wdActiveEndPageNumber
    if dst:
        doc.SaveAs2(str(dst), FileFormat=17)   # wdFormatPDF
    doc.Close(False)
    print(f"{src.name}: pages={pages} words={words} references_start_page={ref_page}")
finally:
    word.Quit()
