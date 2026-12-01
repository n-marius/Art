# malstil.py

Wandelt Fotos in flächige Illustrationen um: wenige große Farbflächen, klare Kanten, Schattierung über einige Farbstufen. Es kommt keine KI zum Einsatz, nur klassische Bildverarbeitung (GrabCut, Mean-Shift, k-Means).

## Einrichtung (einmalig)
```
pip install opencv-python-headless numpy scikit-learn pillow
```

## Aufruf
```
python3 malstil.py eingabe/*.jpg                              # alle Hintergründe, 30x40 cm, 300 dpi
python3 malstil.py eingabe/IMG_1678.jpg --hintergrund petrol bogen --format 20x30
```
Ergebnisse landen in `ausgabe/` als `<Bild>_<Hintergrund>_<Format>.png`.

- `--hintergrund`: `original`, `petrol`, `bogen`, `sonne`, `terrakotta` oder `alle`
- `--format`: 10x15, 13x18, 15x20, 20x30, 30x40, 40x50, 40x60, 50x70, 60x80, A4, A3, original; `--dpi` (Standard 300)
- `--farben-motiv` (8), `--farben-hintergrund` (7), `--farben-detail` (4)
- `--stil` (0.55): 0 = Originalfarben, 1 = volle Stilpalette
- `--vereinfachung` (1.0): größer = gröbere Flächen, kleiner = mehr Details
- `--kontrast` (3.0): Kontrastanhebung in dunklen Partien (Augen in dunkler Gesichtsmaske)

## Motive (motive.json)
Für jedes Foto mit Hund wird ein Rechteck um das Motiv eingetragen, relativ zur Bildgröße: `[links, oben, rechts, unten]`, Werte 0 bis 1. Fotos ohne Eintrag werden als Ganzes stilisiert, dann gibt es nur den Originalhintergrund.
