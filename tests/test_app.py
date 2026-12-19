"""End-to-End-Tests: steuert echte Browser und prüft die erzeugten PDFs.

python tests/test_app.py [--browser chrome|edge|firefox] [--out ORDNER]   (Standard: temporärer Ordner)
"""
import argparse
import base64
import functools
import http.server
import io
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Error as PlaywrightError, sync_playwright
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
URL = (ROOT / "index.html").as_uri()
ANDROID = ("Mozilla/5.0 (Linux; Android 14; SM-S921B) AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/130.0.0.0 Mobile Safari/537.36")
COLORS = {"rot": (200, 30, 30), "gruen": (20, 140, 40), "blau": (30, 60, 200), "gelb": (225, 190, 0)}
rng = np.random.default_rng(1)


def invoice(w, h, color):
    """Rechnungsfoto mit Schattenverlauf, Rauschen und farbigem Balken am oberen Rand."""
    img = Image.new("RGB", (w, h), (236, 233, 225))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, h // 8], fill=COLORS[color])
    size = max(10, min(w, h) // 45)
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default(size)
    for i, y in enumerate(range(h // 8 + size * 2, h - size * 3, int(size * 1.9))):
        d.text((w // 12, y), f"{i + 1:02d}  GOÄ {3000 + i * 7}  Ärztliche Leistung, Beratung  {i * 3.7 + 10:.2f} EUR",
               fill=(45, 45, 60), font=font)
    a = np.asarray(img, dtype=np.float32)
    a = a * np.linspace(1.0, 0.82, w, dtype=np.float32)[None, :, None]
    # Papierstruktur und Sensorrauschen sind bei Handyfotos mehrere Pixel groß, teils farbig
    grain = rng.normal(0, 5, (h // 4 + 1, w // 4 + 1, 1)) + rng.normal(0, 2.5, (h // 4 + 1, w // 4 + 1, 3))
    a += grain.astype(np.float32).repeat(4, 0).repeat(4, 1)[:h, :w]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def make_images(d):
    def save(name, img, **kw):
        img.save(d / name, quality=93, **kw)
        return d / name
    files = {
        "hoch": save("1_hoch_12mp.jpg", invoice(3000, 4000, "rot")),
        "quer": save("2_quer.jpg", invoice(4000, 3000, "gruen")),
        "gross": save("4_50mp.jpg", invoice(6120, 8160, "gelb")),
    }
    exif = Image.Exif()
    exif[0x0112] = 6  # Sensorbild liegt quer, aufrecht ist es hochformatig
    upright = invoice(3000, 4000, "blau")
    files["exif6"] = save("3_exif6.jpg", upright.transpose(Image.Transpose.ROTATE_90), exif=exif)
    small = Image.new("RGBA", (500, 700), (0, 0, 0, 0))
    ImageDraw.Draw(small).rectangle([0, 0, 500, 87], fill=COLORS["rot"] + (255,))
    small.save(d / "5_transparent.png")
    files["png"] = d / "5_transparent.png"
    files["heic"] = d / "6_kaputt.heic"
    files["heic"].write_bytes(b"\0\0\0\x18ftypheic" + b"\0" * 200)
    return files


MARKS = [(.1, .1), (.9, .1), (.9, .9), (.1, .9)]     # schwarze Quadrate auf dem Testblatt, Anteile der Blattgröße


def sheet_photo(w, h, quad, ground="dunkel", shadow=False):
    """Weißes A4-Blatt mit Text und vier Marken, perspektivisch auf einen Tisch gelegt. quad: Ecken in Anteilen."""
    sw, sh = 1240, 1754
    sheet = Image.new("RGB", (sw, sh), (240, 238, 233))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default(26)
    for i, y in enumerate(range(260, 1500, 48)):
        d.text((170, y), f"{i + 1:02d}  GOÄ {3000 + i * 7}  Ärztliche Leistung, Beratung  {i * 3.7 + 10:.2f} EUR", fill=(45, 45, 60), font=font)
    for x, y in MARKS:
        d.rectangle([x * sw - 25, y * sh - 25, x * sw + 25, y * sh + 25], fill=(15, 15, 15))
    pts = [(x * w, y * h) for x, y in quad]
    rows, rhs = [], []
    for (x, y), (u, v) in zip(pts, [(0, 0), (sw, 0), (sw, sh), (0, sh)]):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    coeffs = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    table = Image.fromarray(table_photo(w, h, ground))
    table.paste(sheet.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR), (0, 0), mask)
    a = np.asarray(table, dtype=np.float32)
    if shadow:                          # weicher Schatten schräg über Blatt und Tisch
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        a = a * (1 - .35 / (1 + np.exp(-(x / w * .8 + y / h * .6 - .75) * 30)))[..., None]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def table_photo(w, h, ground):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if ground == "holz":
        grain = 14 * np.sin(y / h * 220 + 3 * np.sin(x / w * 6)) - 45 * (y / h * 6 % 1 < .03)
        a = np.array((165, 115, 70), np.float32) + grain[..., None]
    else:
        a = np.broadcast_to(np.array((60, 55, 52), np.float32), (h, w, 3))
    noise = rng.normal(0, 5, (h // 4 + 1, w // 4 + 1, 1)).astype(np.float32).repeat(4, 0).repeat(4, 1)[:h, :w]
    return (a + noise).clip(0, 255).astype(np.uint8)


# Name: (Breite, Höhe, echte Ecken, Untergrund, Schatten)
SHEETS = {
    "dunkel": (3000, 4000, [(.12, .10), (.88, .12), (.90, .88), (.10, .90)], "dunkel", False),
    "schraeg": (3000, 4000, [(.22, .15), (.80, .13), (.93, .88), (.08, .86)], "holz", False),
    "gedreht": (3000, 4000, [(.24, .09), (.91, .20), (.77, .90), (.09, .79)], "holz", False),
    "schatten": (3000, 4000, [(.14, .12), (.86, .09), (.90, .90), (.11, .87)], "holz", True),
    "50mp": (6120, 8160, [(.16, .12), (.87, .10), (.90, .88), (.12, .91)], "holz", True),
}


def make_sheets(d):
    files = {}
    for name, args in SHEETS.items():
        files[name] = d / f"blatt_{name}.jpg"
        sheet_photo(*args).save(files[name], quality=92)
    files["ohne"] = d / "blatt_ohne.jpg"
    Image.fromarray(table_photo(3000, 4000, "holz")).save(files["ohne"], quality=92)
    return files


def bar_side(page):
    """Wo liegt der Farbbalken auf der gerenderten Seite, und welche Farbe hat er?"""
    pix = page.get_pixmap(dpi=40)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)
    h, w = a.shape[:2]
    spots = {"oben": a[int(h * .08) + 3, w // 2], "unten": a[-int(h * .08) - 4, w // 2],
             "links": a[h // 2, int(w * .08) + 3], "rechts": a[h // 2, -int(w * .08) - 4]}
    side = max(spots, key=lambda k: spots[k].max() - spots[k].min())
    color = min(COLORS, key=lambda c: abs(spots[side] - np.array(COLORS[c])).sum())
    return side, color


def check_pdf(data, expected, title):
    """expected: Liste aus (Ausrichtung, Balkenseite, Farbe). Liefert die Byte-Größe je Seitenbild."""
    r = PdfReader(io.BytesIO(data), strict=True)
    assert len(r.pages) == len(expected), len(r.pages)
    assert r.metadata.title == title, r.metadata.title
    assert r.metadata.creation_date
    # Jeder xref-Eintrag muss exakt auf sein Objekt zeigen
    start = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", data)[1])
    for n, off in enumerate(re.findall(rb"(\d{10}) 00000 n ", data[start:]), 1):
        assert data[int(off):].startswith(b"%d 0 obj" % n), n
    doc = pymupdf.open(stream=data, filetype="pdf")
    assert not doc.is_repaired
    sizes = []
    for page, (orient, side, color) in zip(doc, expected):
        assert (round(page.rect.width), round(page.rect.height)) == ((595, 842) if orient == "hoch" else (842, 595))
        box = page.get_image_rects(page.get_images()[0][0])[0]
        assert min(box.x0, box.y0) >= 19.9 and abs(box.x0 + box.x1 - page.rect.width) < .1
        assert abs(box.y0 + box.y1 - page.rect.height) < .1
        if side:
            assert bar_side(page) == (side, color), (bar_side(page), side, color)
        sizes.append(len(doc.xref_stream_raw(page.get_images()[0][0])))
    return sizes


def wait(page, script, arg=None, seconds=90):
    """Wie wait_for_function, das aber an der strengen CSP der App scheitert."""
    end = time.monotonic() + seconds
    while not page.evaluate(script, arg):
        assert time.monotonic() < end, f"Zeitüberschreitung: {script}"
        page.wait_for_timeout(50)


def ready(page, n):
    wait(page, "n => document.querySelectorAll('.page').length === n && !document.querySelector('.busy')", n)


def download(page, button="#main"):
    with page.expect_download() as d:
        page.click(button)
    return d.value.suggested_filename, Path(d.value.path()).read_bytes()


def desktop(browser, files, out, name):
    ctx = browser.new_context(accept_downloads=True, viewport={"width": 1200, "height": 900})
    page = ctx.new_page()
    requests, errors = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    assert page.is_visible("#empty") and not page.is_visible("#bar")

    # Alle Bilder, dazwischen ein unlesbares
    page.set_input_files("#gal", [files[k] for k in ("hoch", "quer", "heic", "exif6", "gross", "png")])
    ready(page, 5)
    assert "HEIC" in page.inner_text("#error")
    assert "5 Seiten · ca." in page.inner_text("#size") and "MB" in page.inner_text("#orig")
    page.screenshot(path=out / f"{name}_desktop.png")
    estimate = page.inner_text("#size")

    fn, data = download(page)
    assert re.fullmatch(r"Rechnung_\d{4}-\d\d-\d\d\.pdf", fn), fn
    base = [("hoch", "oben", "rot"), ("quer", "oben", "gruen"), ("hoch", "oben", "blau"),
            ("hoch", "oben", "gelb"), ("hoch", "oben", "rot")]
    sizes = check_pdf(data, base, fn)
    wait(page, "document.getElementById('size').textContent.includes('✓')")
    print(f"  E-Mail: {[s // 1024 for s in sizes]} KB | {estimate} -> {page.inner_text('#size')} | {page.inner_text('#orig')}")
    assert all(s <= 250 * 1024 for s in sizes), sizes
    (out / f"{name}_email.pdf").write_bytes(data)

    # Drehen, verschieben, löschen, rückgängig, Dateiname
    card = lambda i, a: page.click(f".page:nth-child({i}) [data-a={a}]")
    card(1, "rot")
    card(2, "rot"); card(2, "rot")
    card(3, "rot"); card(3, "rot"); card(3, "rot")
    card(4, "left")                     # gelb vor blau
    card(5, "del")
    assert page.locator(".page").count() == 4
    page.click("#toast button")
    assert page.locator(".page").count() == 5
    card(5, "del")
    page.fill("#name", "Dr. Müller: März")
    fn, data = download(page)
    assert fn == "Dr. Müller_ März.pdf", fn
    moved = [("quer", "rechts", "rot"), ("quer", "unten", "gruen"), ("hoch", "oben", "gelb"), ("quer", "links", "blau")]
    check_pdf(data, moved, fn)

    # Drag & Drop zum Umsortieren
    page.drag_and_drop(".page:nth-child(4) .thumb", ".page:nth-child(1) .thumb")
    check_pdf(download(page)[1], [moved[3], *moved[:3]], fn)

    # Große Vorschau
    card(1, "view")
    wait(page, "document.querySelector('#preview img').naturalWidth > 0")
    page.screenshot(path=out / f"{name}_vorschau.png")
    page.keyboard.press("Escape")

    # Qualitätsstufen und Dokumentmodus
    expected = [moved[3], *moved[:3]]
    result = {}
    for label, value in (("Klein", "klein"), ("Hoch", "hoch"), ("E-Mail", "email")):
        page.check(f"[name=q][value={value}]", force=True)
        ready(page, 4)
        result[value] = check_pdf(download(page)[1], expected, fn)
        print(f"  {label}: {[s // 1024 for s in result[value]]} KB")
    assert all(s <= 120 * 1024 for s in result["klein"]), result["klein"]
    assert sum(result["hoch"]) > sum(result["email"])
    page.check("#doc")
    ready(page, 4)
    data = download(page)[1]
    (out / f"{name}_dokument.pdf").write_bytes(data)
    gray = check_pdf(data, [(o, None, None) for o, _, _ in expected], fn)
    print(f"  E-Mail + Dokumentmodus: {[s // 1024 for s in gray]} KB")
    assert sum(gray) < sum(result["email"])
    pix = pymupdf.open(stream=data, filetype="pdf")[1].get_pixmap(dpi=60)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)
    assert (a.max(2) - a.min(2)).max() <= 6, "nicht grau"

    # Einfügen und Ablegen von Dateien
    for kind in ("paste", "drop"):
        n = page.locator(".page").count()
        page.evaluate("""async kind => {
          const c = document.createElement('canvas'); c.width = 300; c.height = 400;
          const b = await new Promise(r => c.toBlob(r));
          const dt = new DataTransfer(); dt.items.add(new File([b], 'x.png', {type: 'image/png'}));
          const e = kind === 'paste' ? new ClipboardEvent('paste', {clipboardData: dt, bubbles: true, cancelable: true})
                                     : new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true});
          document.body.dispatchEvent(e);
        }""", kind)
        ready(page, n + 1)

    # „Neu“ fragt nach, solange nicht exportiert wurde
    page.click("#reset")
    assert page.locator(".page").count() == 6
    page.click("#reset")
    assert page.is_visible("#empty") and not page.is_visible("#bar")

    # Einstellungen überleben ein Neuladen
    page.reload()
    assert page.is_checked("#doc") and page.is_checked("[value=email]")

    external = [u for u in requests if not u.startswith(("file:", "blob:", "data:"))]
    local = {u for u in requests if u.startswith("file:")}
    assert not external and local == {URL}, (external, local)
    assert not errors, errors
    ctx.close()


def editor_quad(page):
    """Ecken im offenen, ungedrehten Editor als Anteile des Fotos."""
    return np.array(page.evaluate("""() => {
      const r = document.getElementById('cropImg').getBoundingClientRect();
      return [...document.querySelectorAll('.corner')].map(c => {
        const b = c.getBoundingClientRect();
        return [(b.x + b.width / 2 - r.x) / r.width, (b.y + b.height / 2 - r.y) / r.height];
      });
    }"""))


def check_flat(data, index):
    """Das Seitenbild ist reines Blatt in A4-Proportion, und alle vier Marken sitzen an ihrem Platz."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    page = doc[index]
    assert not page.get_text().strip()
    image = page.get_images()
    assert len(image) == 1
    box = page.get_image_rects(image[0][0])[0]
    assert abs(box.height / box.width - 2 ** .5) < .005 and abs(box.x0 - 20) < .1, box       # füllt bis auf den Rand
    raw = Image.open(io.BytesIO(doc.extract_image(image[0][0])["image"])).convert("L")
    a = np.asarray(raw, dtype=float)
    h, w = a.shape
    for k in (3, -4):                   # kein Tisch an den vier Rändern
        for edge in (a[k], a[:, k]):
            assert np.percentile(edge, 5) > 120, (index, k, np.percentile(edge, 5))
    for x, y in MARKS:
        x0, y0, r = int(x * w), int(y * h), int(w * .05)
        ys, xs = np.nonzero(a[y0 - r:y0 + r, x0 - r:x0 + r] < 70)
        dx, dy = (xs.mean() - r) / w, (ys.mean() - r) / h
        assert abs(dx) < .015 and abs(dy) < .015, (index, x, y, dx, dy)


def crop(browser, sheets, out, name):
    """Blatterkennung, Entzerrung und Zuschnitt-Editor."""
    ctx = browser.new_context(accept_downloads=True, viewport={"width": 1200, "height": 900})
    ctx.add_init_script("""
      window.urls = new Set();
      const make = URL.createObjectURL, drop = URL.revokeObjectURL;
      URL.createObjectURL = b => { const u = make.call(URL, b); if (b.type.startsWith('image/')) urls.add(u); return u; };
      URL.revokeObjectURL = u => { urls.delete(u); drop.call(URL, u); };""")
    page = ctx.new_page()
    problems = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("console", lambda m: problems.append(m.text) if m.type in ("warning", "error") else None)
    page.goto(URL)
    assert page.is_checked("#auto")

    times = {}
    for n, (key, file) in enumerate(sheets.items(), 1):
        start = time.perf_counter()
        page.set_input_files("#gal", file)
        ready(page, n)
        times[key] = time.perf_counter() - start
    print("  Zeit je Bild:", ", ".join(f"{k} {t:.2f} s" for k, t in times.items()))
    assert max(t for k, t in times.items() if k != "50mp") < 2.5, times
    page.screenshot(path=out / f"{name}_zuschnitt.png")

    cut = lambda i: page.click(f".page:nth-child({i}) [data-a=cut]")
    last = len(sheets)
    assert [page.locator(f".page:nth-child({i}) .cut.check").count() for i in range(1, last + 1)] == [0] * (last - 1) + [1]
    errors = {}
    for i, (key, args) in enumerate(SHEETS.items(), 1):
        cut(i)
        errors[key] = np.abs(editor_quad(page) - np.array(args[2])).max()
        page.click("#cropCancel")
    print("  Größter Eckenfehler:", ", ".join(f"{k} {e * 100:.2f} %" for k, e in errors.items()))
    assert max(errors.values()) < .015, errors

    data = download(page)[1]
    (out / f"{name}_zuschnitt.pdf").write_bytes(data)
    for i in range(last - 1):
        check_flat(data, i)
    whole = lambda d, i: next(iter(pymupdf.open(stream=d, filetype="pdf")[i].get_images()))[2:4]
    assert whole(data, last - 1) == (1238, 1650), whole(data, last - 1)       # unverändert übernommen

    # Ecke ziehen: Lupe erscheint, die Ecke folgt und wird gespeichert
    def drag(i, u, v, shot=None):
        c = page.locator(".corner").nth(i).bounding_box()
        r = page.locator("#cropImg").bounding_box()
        page.mouse.move(c["x"] + c["width"] / 2 + 5, c["y"] + c["height"] / 2 + 5)
        page.mouse.down()
        page.mouse.move(r["x"] + u * r["width"] + 5, r["y"] + v * r["height"] + 5, steps=8)
        assert page.is_visible("#loupe")
        if shot:
            page.screenshot(path=out / shot)
        page.mouse.up()
        assert not page.is_visible("#loupe")
    cut(last)
    drag(0, .2, .25)
    drag(2, .8, .75, f"{name}_editor.png")
    page.click("#cropDone")
    ready(page, last)
    assert page.locator(".cut.check").count() == 0
    cut(last)
    assert np.abs(editor_quad(page) - [(.2, .25), (1, 0), (.8, .75), (0, 1)]).max() < .005

    # Überkreuzen ist unmöglich
    drag(0, .95, .95)
    q = editor_quad(page)
    turn = [np.cross(np.append(q[(i + 1) % 4] - q[i], 0), np.append(q[(i + 2) % 4] - q[(i + 1) % 4], 0))[2] for i in range(4)]
    assert min(turn) > 0, q
    # Abbrechen verwirft, auch die Drehung
    page.click("#cropRotate")
    page.keyboard.press("Escape")
    cut(last)
    assert np.abs(editor_quad(page)[0] - (.2, .25)).max() < .005
    page.click("#cropAuto")
    assert "Keine Blattkanten" in page.inner_text("#cropHint")
    page.click("#cropCancel")

    # Ganzes Bild, danach zurück zur Automatik
    cut(1)
    page.click("#cropFull")
    page.click("#cropDone")
    ready(page, last)
    assert whole(download(page)[1], 0) == (1238, 1650)
    cut(1)
    page.click("#cropAuto")
    page.click("#cropRotate")
    page.click("#cropDone")
    ready(page, last)
    doc = pymupdf.open(stream=download(page)[1], filetype="pdf")
    assert doc[0].rect.width > doc[0].rect.height                     # im Editor gedreht

    # Im gedrehten Editor folgt die Ecke weiterhin dem Zeiger
    cut(1)
    before = page.locator(".corner").nth(0).bounding_box()
    page.mouse.move(before["x"] + 28, before["y"] + 28)
    page.mouse.down()
    page.mouse.move(before["x"] - 2, before["y"] + 58, steps=4)
    page.mouse.up()
    after = page.locator(".corner").nth(0).bounding_box()
    assert abs(after["x"] - before["x"] + 30) < 1 and abs(after["y"] - before["y"] - 30) < 1, (before, after)
    page.click("#cropCancel")

    # Ausschalten gilt für alle nicht von Hand bearbeiteten Seiten und überlebt ein Neuladen
    page.uncheck("#auto")
    ready(page, last)
    assert whole(download(page)[1], 1) == (1238, 1650) and page.locator(".cut.check").count() == 0
    page.check("#auto")
    ready(page, last)
    for value in ("klein", "hoch"):
        page.check(f"[name=q][value={value}]", force=True)
        ready(page, last)
        check_flat(download(page)[1], 1)
    page.uncheck("#auto")
    ready(page, last)

    # Löschen und „Neu“ geben alle Bilder frei
    page.click(f".page:nth-child({last}) [data-a=del]")
    download(page)
    page.click("#reset")
    assert page.is_visible("#empty")
    assert page.evaluate("urls.size") == 0, page.evaluate("[...urls]")
    page.reload()
    assert not page.is_checked("#auto")

    # „Zurücksetzen (Auto)“ findet das Blatt auch bei ausgeschalteter Automatik
    page.set_input_files("#gal", sheets["schraeg"])
    ready(page, 1)
    cut(1)
    page.click("#cropAuto")
    wait(page, "document.getElementById('cropHint').textContent === 'Automatisch erkannt'")
    page.click("#cropDone")
    ready(page, 1)
    check_flat(download(page)[1], 0)
    assert not problems, problems
    ctx.close()


def crop_touch(browser, sheets, out):
    ctx = browser.new_context(user_agent=ANDROID, viewport={"width": 360, "height": 780}, device_scale_factor=3,
                              is_mobile=True, has_touch=True)
    page = ctx.new_page()
    page.goto(URL)
    page.set_input_files("#gal", [sheets["gedreht"], sheets["ohne"]])
    ready(page, 2)
    page.screenshot(path=out / "mobil_zuschnitt.png")
    page.tap(".page:nth-child(1) [data-a=cut]")
    small = page.evaluate("""[...document.querySelectorAll('#crop button')].map(e => [e.ariaLabel || e.id, e.getBoundingClientRect()])
      .filter(([, r]) => r.width < 48 || r.height < 48 || r.left < -1 || r.right > innerWidth + 1 || r.bottom > innerHeight).map(([t]) => t)""")
    assert not small, small
    old = editor_quad(page)
    b = page.locator(".corner").nth(2).bounding_box()
    x, y = b["x"] + 28, b["y"] + 28
    cdp = ctx.new_cdp_session(page)
    touch = lambda kind, *pts: cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": px, "y": py} for px, py in pts]})
    touch("touchStart", (x, y))
    for k in range(1, 9):
        touch("touchMove", (x - 4 * k, y - 5 * k))
    assert page.is_visible("#loupe")
    lens = page.locator("#loupe").bounding_box()
    assert lens["y"] + lens["height"] < y - 40                          # über dem Finger
    page.screenshot(path=out / "mobil_editor.png")
    touch("touchEnd")
    moved = editor_quad(page) - old
    assert np.abs(moved[[0, 1, 3]]).max() < .003 and moved[2].max() < -.05, moved
    ctx.close()


def mobile(browser, files, out):
    ctx = browser.new_context(user_agent=ANDROID, viewport={"width": 360, "height": 780}, device_scale_factor=2,
                              is_mobile=True, has_touch=True, accept_downloads=True)
    ctx.add_init_script("""
      window.shareMode = 'ok'; window.shared = [];
      navigator.canShare = d => !!d.files?.length;
      navigator.share = async d => {
        if (shareMode !== 'ok') throw new DOMException('x', shareMode);
        const b = new Uint8Array(await d.files[0].arrayBuffer());
        let s = ''; for (const x of b) s += String.fromCharCode(x);
        shared.push({ name: d.files[0].name, type: d.files[0].type, data: btoa(s) });
      };""")
    page = ctx.new_page()
    page.goto(URL)
    page.screenshot(path=out / "mobil_leer.png")
    page.set_input_files("#cam", files["hoch"])
    page.set_input_files("#gal", [files["quer"], files["exif6"]])
    page.tap("#main")                   # sofort, noch während der Verarbeitung
    wait(page, "shared.length === 1")
    got = page.evaluate("shared[0]")
    assert got["type"] == "application/pdf"
    check_pdf(base64.b64decode(got["data"]), [("hoch", "oben", "rot"), ("quer", "oben", "gruen"), ("hoch", "oben", "blau")], got["name"])
    wait(page, "document.getElementById('size').textContent.includes('Geteilt')")
    page.screenshot(path=out / "mobil_seiten.png")

    small = page.evaluate("""[...document.querySelectorAll('button, .seg label, .switch, #name')].filter(e => e.offsetParent)
      .map(e => [e.textContent.trim() || e.ariaLabel || e.id, e.getBoundingClientRect()])
      .filter(([, r]) => r.width < 48 || r.height < 48).map(([t, r]) => `${t}: ${r.width}x${r.height}`)""")
    assert not small, small
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    page.tap(".page:nth-child(1) [data-a=rot]")
    page.evaluate("shareMode = 'AbortError'")
    page.tap("#main")
    wait(page, "!document.getElementById('main').disabled")
    assert "✓" not in page.inner_text("#size")          # Abbruch zählt nicht als Export
    page.evaluate("shareMode = 'NotAllowedError'")
    page.tap("#main")
    wait(page, "document.getElementById('main').textContent === 'Jetzt teilen'")
    page.evaluate("shareMode = 'ok'")
    page.tap("#main")
    wait(page, "shared.length === 2")
    check_pdf(download(page, "#download")[1], [("quer", "rechts", "rot"), ("quer", "oben", "gruen"), ("hoch", "oben", "blau")], got["name"])
    wait(page, "document.getElementById('size').textContent.includes('✓')")
    page.tap("#reset")                                  # nach Export ohne Rückfrage
    assert page.is_visible("#empty")
    page.emulate_media(color_scheme="dark")
    page.set_input_files("#gal", [files["hoch"], files["quer"]])
    ready(page, 2)
    page.screenshot(path=out / "mobil_dunkel.png")
    ctx.close()


def pwa(browser, files, sheets):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            # Wie bei GitHub Pages liegt die App in einem Unterpfad; außerhalb gibt es nichts.
            if not self.path.startswith("/PhotoToPDF/"):
                return self.send_error(404)
            self.path = self.path.removeprefix("/PhotoToPDF")
            if self.path != "/formular":
                return super().do_GET()
            body = (b"<form method=post enctype=multipart/form-data action=share-target>"
                    b"<input type=file name=fotos multiple></form>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/PhotoToPDF/"
    ctx = browser.new_context()
    page = ctx.new_page()
    outside, warnings = [], []
    ctx.on("request", lambda q: outside.append(q.url) if not q.url.startswith((base, "blob:", "data:")) and "favicon" not in q.url else None)
    page.on("console", lambda m: warnings.append(m.text) if m.type in ("warning", "error") else None)
    page.goto(base)
    page.evaluate("navigator.serviceWorker.ready.then(() => 1)")
    wait(page, "!!navigator.serviceWorker.controller")
    cdp = ctx.new_cdp_session(page)
    manifest = cdp.send("Page.getAppManifest")
    assert manifest["url"].endswith("manifest.json") and not manifest["errors"], manifest["errors"]
    problems = [e for e in cdp.send("Page.getInstallabilityErrors")["installabilityErrors"] if e["errorId"] != "in-incognito"]
    assert not problems, problems

    # Teilen aus der Galerie: Android schickt ein Formular an share-target
    page2 = ctx.new_page()
    page2.goto(base + "formular")
    server.shutdown()
    server.server_close()
    page.goto(base)                                      # ab hier offline
    assert page.is_visible("#galBtn")

    page2.set_input_files("input", [files["quer"], files["exif6"]])
    page2.evaluate("document.forms[0].submit()")
    page2.wait_for_selector(".page")
    ready(page2, 2)
    assert page2.url == base, page2.url
    assert page2.evaluate("caches.open('geteilt').then(c => c.keys()).then(k => k.length)") == 0
    check_pdf(download(page2)[1], [("quer", "oben", "gruen"), ("hoch", "oben", "blau")], page2.input_value("#name"))
    page.set_input_files("#gal", sheets["schraeg"])     # der Worker läuft auch über http und offline
    ready(page, 1)
    check_flat(download(page)[1], 0)
    assert not outside and not [w for w in warnings if "Worker" in w], (outside, warnings)
    ctx.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "rechnung-pdf-test")
    ap.add_argument("--browser", choices=["chrome", "edge", "firefox"], help="nur diesen Browser testen")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    files, sheets = make_images(out), make_sheets(out)
    skipped = []
    with sync_playwright() as p:
        for name, start in (("chrome", lambda: p.chromium.launch(channel="chrome")),
                            ("edge", lambda: p.chromium.launch(channel="msedge")),
                            ("firefox", lambda: p.firefox.launch())):
            if args.browser not in (None, name):
                continue
            try:
                browser = start()
            except PlaywrightError as e:
                print(f"{name}: ÜBERSPRUNGEN, startet nicht ({str(e).splitlines()[0]})")
                skipped.append(name)
                continue
            print(name, browser.version)
            crop(browser, sheets, out, name)
            print("  Zuschnitt ok")
            desktop(browser, files, out, name)
            if name == "chrome":
                mobile(browser, files, out)
                crop_touch(browser, sheets, out)
                print("  Handy-Ablauf ok")
                pwa(browser, files, sheets)
                print("  PWA, offline und Share Target ok")
            browser.close()
    print("Bestanden" + (f", übersprungen: {', '.join(skipped)}" if skipped else "") + ". Ausgaben:", out)


if __name__ == "__main__":
    main()
