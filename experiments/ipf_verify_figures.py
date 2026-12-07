"""Validate text bounds in each PDF and canvas bounds in each PNG without exporting image data."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def verify(root):
    dest=root/"analysis/results/figures"
    audit=[]
    for n in range(1,6):
        pages=list(dest.glob(f"{n:02d}_*.pdf"))
        if len(pages)!=1:
            raise ValueError(f"Expected exactly one PDF for figure {n}")
        pdf=pages[0]
        png=pdf.with_suffix(".png")
        with Image.open(png) as im:
            im.load()
            g=im.convert("L")
            content=g.point(lambda v: 255 if v<225 else 0).getbbox()
            if not content or min(content[0],content[1],im.width-content[2],im.height-content[3])<2:
                raise ValueError(f"Ink reaches frame boundary: {png}")
            width,height=im.size
        words=0
        if shutil.which("pdftotext"):
            doc=subprocess.check_output(["pdftotext","-bbox",str(pdf),"-"])
            xml=ElementTree.fromstring(doc)
            pdf_pages=list(xml.iterfind(".//{*}page"))
            if len(pdf_pages)!=1:
                raise ValueError(f"Unexpected page count for {pdf}")
            page=pdf_pages[0]
            w,h=float(page.get("width")),float(page.get("height"))
            for item in page.iterfind(".//{*}word"):
                coords=[float(item.get(key)) for key in ("xMin","yMin","xMax","yMax")]
                if min(coords[:2])<-.1 or coords[2]>w+.1 or coords[3]>h+.1:
                    raise ValueError(f"PDF text lies outside page for {pdf}")
                words+=1
        else:
            import fitz
            with fitz.open(pdf) as document:
                if len(document)!=1:
                    raise ValueError(f"Unexpected page count for {pdf}")
                page=document[0]
                for word in page.get_text("words"):
                    if not (page.rect+(-1,-1,1,1)).contains(fitz.Rect(word[:4])):
                        raise ValueError(f"PDF text outside page for {pdf}")
                    words+=1
        if words<10 or width<800 or height<450:
            raise ValueError(f"Incomplete figure {n}")
        audit.append(dict(figure=n,width_px=width,height_px=height,pdf_words=words,
                          canvas_margin_px=[content[0],content[1],width-content[2],height-content[3]],
                          pdf_sha256=sha(pdf),png_sha256=sha(png)))
    (dest/"verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("Validated all five PDF and PNG pairs on server")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
