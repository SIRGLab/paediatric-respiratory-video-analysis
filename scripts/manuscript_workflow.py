"""Read the embedded workflow figure immediately preceding its caption in a local manuscript."""
from pathlib import PurePosixPath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image
from io import BytesIO


def odt_workflow(archive):
    ns = "urn:oasis:names:tc:opendocument:xmlns:"
    text_ns = "{" + ns + "text:1.0}"
    body = ET.fromstring(archive.read("content.xml")).find(".//{" + ns + "office:1.0}text")
    previous = []
    for paragraph in body.iter(text_ns + "p"):
        caption = "".join(paragraph.itertext()).strip()
        images = [image.get("{http://www.w3.org/1999/xlink}href", "")
                  for image in paragraph.iter("{" + ns + "drawing:1.0}image")]
        if re.match(r"Figure\s+1\s*[:.]", caption, flags=re.I):
            candidates = images or previous
            if len(candidates) == 1:
                path = PurePosixPath(candidates[0])
                if path.parts and path.parts[0] in ("Pictures", "media") and ".." not in path.parts:
                    return archive.read(str(path))
            break
        if images or caption:
            previous = images
    raise ValueError("Expected one embedded image immediately before the Figure 1 caption")


def workflow_image(docx):
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with ZipFile(docx) as archive:
        if "content.xml" in archive.namelist():
            return odt_workflow(archive)
        root = ET.fromstring(archive.read("word/document.xml"))
        for parent in root.iter():
            for child in list(parent):
                if child.tag in (w + "del", w + "moveFrom"):
                    parent.remove(child)
        rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        paths = {rel.get("Id"):rel.get("Target") for rel in rels if rel.get("TargetMode") != "External"}
        previous = []
        for paragraph in root.find(w + "body").findall(w + "p"):
            caption = "".join(el.text or "" for el in paragraph.iter(w + "t")).strip()
            images = [el.get(r + "embed") for el in paragraph.iter(a + "blip")]
            if re.match(r"Figure\s+1\s*[:.]", caption, flags=re.I):
                candidates = images or previous
                if len(candidates) != 1 or candidates[0] not in paths:
                    break
                target = paths[candidates[0]]
                if not target.startswith("media/") or ".." in PurePosixPath(target).parts:
                    break
                return archive.read("word/" + target)
            if images or caption:
                previous = images
    raise ValueError("Expected one embedded image immediately before the Figure 1 caption")


def export_workflow(docx, directory):
    data = workflow_image(docx)
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError("Expected a PNG workflow figure")
        image.load()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "figure1_pipeline.png").write_bytes(data)
        image.convert("RGB").save(directory / "figure1_pipeline.pdf", resolution=300)
