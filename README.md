# Rechnung → PDF

Macht aus einem oder mehreren Fotos ein kleines PDF zum Verschicken per E-Mail. Das Blatt wird automatisch erkannt, zugeschnitten und gerade gerichtet. Alles läuft im Browser, es wird nichts hochgeladen.

## Lokal öffnen

`index.html` doppelklicken. Die anderen Dateien werden dafür nicht gebraucht. Installation und „Teilen an die App“ funktionieren nur über eine `https`-Adresse.

## Auf GitHub Pages veröffentlichen

1. Auf GitHub ein neues Repository anlegen.
2. `index.html`, `manifest.json`, `sw.js` und die drei `icon-*.png` ins Hauptverzeichnis hochladen.
3. **Settings → Pages → Deploy from a branch**, Branch `main`, Ordner `/ (root)`, **Save**.
4. Nach etwa einer Minute ist die App unter `https://<name>.github.io/<repository>/` erreichbar.

Öffentlich ist nur die leere App. Keine Rechnungen oder Testfotos ins Repository legen.

Nach einer Änderung zeigt die installierte App beim ersten Start noch die alte Version und ab dem zweiten die neue.

## Am Galaxy S24 installieren

1. Die Adresse in **Chrome** öffnen.
2. Menü **⋮ → Zum Startbildschirm hinzufügen → Installieren**. In Samsung Internet: **☰ → Seite hinzufügen zu → Startbildschirm**.
3. Danach in der Galerie Fotos markieren → **Teilen** → **Rechnung PDF**. Der Eintrag kann nach der Installation ein paar Minuten auf sich warten lassen.

## Zuschnitt

- **✂️** auf dem Vorschaubild öffnet den Editor: Ecken ziehen, drehen, ganzes Bild oder zurück zur Automatik.
- **Zuschnitt prüfen** heißt: Es wurden keine vier Blattkanten sicher erkannt, das Foto ist unverändert. Am besten klappt es, wenn das ganze Blatt mit etwas Rand auf einem dunkleren Untergrund liegt.
- Abschalten lässt sich das unter **Automatisch zuschneiden**.

## Gut zu wissen

- Seiten werden nicht gespeichert. Wer die App schließt oder neue Fotos aus der Galerie an sie teilt, bevor das PDF exportiert ist, verliert die bisherigen Seiten.
- HEIC-Fotos kann Chrome nicht lesen. In der Samsung-Kamera unter **Einstellungen → Erweiterte Bildoptionen** „Bilder mit hoher Effizienz“ ausschalten.

## Tests

```
pip install playwright pypdf pillow numpy pymupdf
playwright install firefox
python tests/test_app.py
```

Die Tests erzeugen Beispielbilder und steuern installiertes Chrome und Edge sowie Firefox.
