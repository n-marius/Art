#!/usr/bin/env python3
"""Wandelt Fotos in flächige Illustrationen (wenige große Farbflächen, klare Kanten).

Ablauf: Motiv freistellen (GrabCut, rechteckvorgabe aus motive.json) -> kantenerhaltend
glätten -> Farben getrennt für Motiv und Hintergrund reduzieren -> Farben an eine
Stilpalette angleichen -> kleine Flächen auflösen, Kanten runden -> in Zielgröße rendern.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans

# --------------------------------------------------------------------------- Palette
PALETTE_HEX = {
    "offwhite": "#FBF5EC", "creme_hell": "#F5E6D3", "creme": "#EED6BC", "pfirsich": "#EBC3A0",
    "sand": "#D9B48F", "latte": "#B8906E", "apricot": "#E3A47F", "koralle": "#E57C5E",
    "rotorange": "#D9573F", "terrakotta": "#B4473A", "rose_hell": "#F4D3C6", "pink": "#E2728E",
    "gelb": "#F5C94C", "ocker": "#E0A33E", "hellblau": "#A9CDEA", "mittelblau": "#6E9CC6",
    "petrol": "#2F6A98", "mauve": "#9590AE", "violettgrau": "#5E5674", "aubergine": "#3E3238",
    "fast_schwarz": "#231C20", "salbei": "#A7BB8C", "moosgruen": "#6F9160", "tannengruen": "#3E5E4A",
    "heu": "#C9A673", "holzbraun": "#9A7652", "kastanie": "#7A4A33", "hellgrau": "#CFC8C3",
    "mittelgrau": "#8E8582",
}


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def rgb2lab(rgb):
    return cv2.cvtColor(np.asarray(rgb, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)


def lab2rgb(lab):
    return np.clip(cv2.cvtColor(np.asarray(lab, np.float32).reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(-1, 3), 0, 1)


PAL_LAB = rgb2lab(np.stack([hex2rgb(v) for v in PALETTE_HEX.values()]))

# --------------------------------------------------------------------------- Formate
FORMATE_CM = {  # kurze x lange Seite
    "10x15": (10, 15), "13x18": (13, 18), "15x20": (15, 20), "20x30": (20, 30), "30x40": (30, 40),
    "40x50": (40, 50), "40x60": (40, 60), "50x70": (50, 70), "60x80": (60, 80),
    "A4": (21, 29.7), "A3": (29.7, 42),
}


# --------------------------------------------------------------------------- Hilfsfunktionen
def lade_bild(pfad):
    img = ImageOps.exif_transpose(Image.open(pfad)).convert("RGB")
    return np.asarray(img, np.float32) / 255.0


def freistellen(rgb, rect_rel, iterationen=6):
    """GrabCut (klassisches Graph-Cut-Verfahren) innerhalb eines Rechtecks. Liefert bool-Maske."""
    h, w = rgb.shape[:2]
    s = 900 / max(h, w)
    small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    bgr8 = (cv2.cvtColor(small, cv2.COLOR_RGB2BGR) * 255).astype(np.uint8)
    sh, sw = small.shape[:2]
    x0, y0, x1, y1 = rect_rel
    rect = (int(x0 * sw), int(y0 * sh), int((x1 - x0) * sw), int((y1 - y0) * sh))
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr8, mask, rect, bgd, fgd, iterationen, cv2.GC_INIT_WITH_RECT)
    m = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # aufräumen: Löcher schließen, Krümel entfernen, nur große Komponenten behalten
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        groesste = stats[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.15 * groesste]
        m = np.isin(lab, keep).astype(np.uint8)
    inv = 1 - m  # Löcher füllen
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        if x > 0 and y > 0 and x + bw < sw and y + bh < sh and a < 0.02 * sh * sw:
            m[lab == i] = 1
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
    return m > 0.5


def zuschnitt(rgb, maske, format_name, dpi):
    """Schneidet auf das Seitenverhältnis des Formats zu (Motiv bleibt im Bild) und liefert Zielgröße."""
    h, w = rgb.shape[:2]
    hoch = h >= w
    if format_name == "original":
        lang = 4800
        return rgb, maske, ((int(lang * w / h), lang) if hoch else (lang, int(lang * h / w)))
    a, b = FORMATE_CM[format_name]
    px_kurz, px_lang = round(a / 2.54 * dpi), round(b / 2.54 * dpi)
    ziel = (px_kurz, px_lang) if hoch else (px_lang, px_kurz)  # (Breite, Höhe)
    ratio = ziel[0] / ziel[1]
    if maske is not None and maske.any():
        ys, xs = np.nonzero(maske)
        fx, fy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    else:
        fx, fy = w / 2, h / 2
    if w / h > ratio:  # zu breit
        nw = int(h * ratio)
        x = int(np.clip(fx - nw / 2, 0, w - nw))
        sl = (slice(0, h), slice(x, x + nw))
    else:
        nh = int(w / ratio)
        y = int(np.clip(fy - nh / 2, 0, h - nh))
        sl = (slice(y, y + nh), slice(0, w))
    return rgb[sl], (maske[sl] if maske is not None else None), ziel


def meanshift(rgb, sp, sr, scale=1.0):
    h, w = rgb.shape[:2]
    src = rgb if scale == 1.0 else cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    bgr8 = (cv2.cvtColor(src, cv2.COLOR_RGB2BGR) * 255).astype(np.uint8)
    out = cv2.pyrMeanShiftFiltering(bgr8, sp, sr, maxLevel=1)
    out = cv2.bilateralFilter(out, 9, 30, 7)
    out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if scale != 1.0:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def quantisieren(lab_px, k, seed=0):
    rng = np.random.default_rng(seed)
    probe = lab_px[rng.choice(len(lab_px), min(len(lab_px), 60000), replace=False)]
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(probe * np.array([1.2, 1, 1], np.float32))
    zentren = km.cluster_centers_ / np.array([1.2, 1, 1])
    labels = km.predict(lab_px * np.array([1.2, 1, 1], np.float32))
    return zentren.astype(np.float32), labels


def stilisieren(zentren, staerke, fell=False, aufhellen=0.08, detail=False):
    """Zieht jede Farbe Richtung nächster Palettenfarbe; begrenzt beim Fell die Sättigung."""
    out = []
    for c in zentren:
        d = (PAL_LAB - c) * np.array([0.6, 1, 1], np.float32)
        p = PAL_LAB[np.argmin((d ** 2).sum(1))]
        n = c + staerke * (p - c)
        chroma0 = np.hypot(c[1], c[2])
        if fell and chroma0 < 40:
            # Fell: Farbton Richtung Pfirsich/Creme drehen, Sättigung deckeln (kein kräftiges Orange)
            n = c.copy()
            hue = np.degrees(np.arctan2(c[2], c[1]))
            if n[0] > 30:
                hue = hue + 0.65 * (62 - hue)
                cz = 16.0 if n[0] > 78 else (22.0 if n[0] > 55 else 18.0)
                n[0] = n[0] + 0.18 * (100 - n[0])
            else:  # dunkle Partien (Maske, Ohren): warmes Aubergine statt Schwarz
                hue = hue + 0.6 * (20 - hue)
                cz = 9.0
                n[0] = 12 + 1.0 * n[0]
            ch = min(max(chroma0, 0.6 * cz), cz)
            n[1], n[2] = ch * np.cos(np.radians(hue)), ch * np.sin(np.radians(hue))
            out.append(n)
            continue
        if detail:  # Details (Augen etc.) etwas kräftiger, damit sie sich abheben
            n[1:] *= 1.35
        n[0] = n[0] + aufhellen * (100 - n[0]) * (n[0] > 30)
        if not fell and not detail:
            n[0] = 24 + 0.78 * n[0]  # Hintergrund: keine tiefen Schwärzen
        out.append(n)
    return np.array(out, np.float32)


def flaechen_glaetten(labels, ids, region, sigma):
    """Normalisierte weiche Mehrheitsentscheidung je Region: rundet Kanten, schluckt Kleinteile."""
    reg = region.astype(np.float32)
    norm = cv2.GaussianBlur(reg, (0, 0), sigma) + 1e-6
    best = np.full(labels.shape, -1.0, np.float32)
    out = labels.copy()
    for i in ids:
        m = cv2.GaussianBlur((labels == i).astype(np.float32), (0, 0), sigma) / norm
        upd = (m > best) & region
        out[upd] = i
        best[upd] = m[upd]
    return out


def kleine_flaechen_aufloesen(labels, ids, region, min_area):
    ids = list(ids)
    for _ in range(2):
        for i in ids:
            n, cc, stats, _ = cv2.connectedComponentsWithStats(((labels == i) & region).astype(np.uint8), connectivity=4)
            for j in range(1, n):
                x, y, bw, bh, a = stats[j]
                if a >= min_area:
                    continue
                x0, y0 = max(x - 2, 0), max(y - 2, 0)
                x1, y1 = min(x + bw + 2, labels.shape[1]), min(y + bh + 2, labels.shape[0])
                comp = (cc[y0:y1, x0:x1] == j).astype(np.uint8)
                ring = cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(bool) & ~comp.astype(bool)
                ring &= region[y0:y1, x0:x1]
                nb = labels[y0:y1, x0:x1][ring]
                nb = nb[np.isin(nb, ids) & (nb != i)]
                if len(nb):
                    labels[y0:y1, x0:x1][comp.astype(bool)] = np.bincount(nb).argmax()
    return labels


def rendern(labels, n_labels, ziel, sigma=1.3, M=None, rand_label=None):
    """Skaliert die Labelkarte weich auf Zielgröße -> glatte, vektorartige Kanten.
    M: optionale 2x3-Affinmatrix (Arbeits- -> Zielkoordinaten); Fläche außerhalb erhält rand_label."""
    W, H = ziel
    if M is None:
        M = np.array([[W / labels.shape[1], 0, 0], [0, H / labels.shape[0], 0]], np.float32)
    best = np.full((H, W), -1.0, np.float32)
    out = np.zeros((H, W), np.uint8)
    for i in range(n_labels):
        m = (labels == i).astype(np.float32)
        if not m.any():
            continue
        m = cv2.GaussianBlur(m, (0, 0), sigma)
        m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=1.0 if i == rand_label else 0.0)
        upd = m > best
        out[upd] = i
        best[upd] = m[upd]
    return out


# --------------------------------------------------------------------------- Hintergründe
class Leinwand:
    def __init__(self, W, H, farbe):
        self.W, self.H = W, H
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.img = np.empty((H, W, 3), np.float32)
        self.img[:] = hex2rgb(farbe)

    def _malen(self, d, farbe):
        a = np.clip(0.5 - d, 0, 1)[..., None]
        self.img = self.img * (1 - a) + hex2rgb(farbe) * a

    def kreis(self, cx, cy, r, farbe):
        self._malen(np.hypot(self.xx - cx, self.yy - cy) - r, farbe)

    def ellipse(self, cx, cy, rx, ry, farbe):
        self._malen((np.hypot((self.xx - cx) / rx, (self.yy - cy) / ry) - 1) * min(rx, ry), farbe)

    def rechteck(self, x0, y0, x1, y1, farbe, radius=0):
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - radius, (y1 - y0) / 2 - radius
        qx, qy = np.abs(self.xx - cx) - hw, np.abs(self.yy - cy) - hh
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
        self._malen(d, farbe)

    def bogen(self, cx, oben, unten, breite, farbe):
        r = breite / 2
        d_kreis = np.hypot(self.xx - cx, self.yy - (oben + r)) - r
        qx, qy = np.abs(self.xx - cx) - r, np.abs(self.yy - (oben + r + unten) / 2) - (unten - oben - r) / 2
        d_rect = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
        self._malen(np.minimum(d_kreis, d_rect), farbe)


def hintergrund(name, W, H, bbox):
    x0, y0, x1, y1 = bbox
    bw, bh, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
    am_rand = y1 >= H - 3  # Motiv steht am unteren Rand: kein Boden, kein Schatten
    boden = H + 10 if am_rand else min(y1 - 0.07 * bh, H - 0.04 * H)
    if name == "petrol":
        L = Leinwand(W, H, PALETTE_HEX["petrol"])
        r = min(0.62 * max(bw, 0.75 * bh), 0.48 * W)
        L.kreis(cx, y0 + 0.42 * bh, r, "#F1CFAE")
        L.rechteck(-10, boden, W + 10, H + 10, PALETTE_HEX["koralle"])
        if not am_rand: L.ellipse(cx, boden + 0.02 * bh, 0.55 * bw, 0.045 * bh, "#C9604A")
    elif name == "bogen":
        L = Leinwand(W, H, PALETTE_HEX["rose_hell"])
        br = min(1.45 * bw, 0.86 * W)
        L.bogen(cx, max(y0 - 0.12 * bh, 0.04 * H), boden + 5, br, "#FBF0E4")
        L.rechteck(-10, boden, W + 10, H + 10, "#E98B6F")
        if not am_rand: L.ellipse(cx, boden + 0.02 * bh, 0.55 * bw, 0.045 * bh, "#CF7058")
    elif name == "sonne":
        L = Leinwand(W, H, "#F3E4D2")
        br = min(1.55 * bw, 0.84 * W)
        oben = max(y0 - 0.18 * bh, 0.04 * H)
        L.bogen(cx, oben - 0.02 * H, boden + 5, br + 0.05 * W, PALETTE_HEX["mauve"])
        L.bogen(cx, oben, boden + 5, br, PALETTE_HEX["hellblau"])
        L.kreis(cx + 0.24 * br, oben + 0.30 * br, 0.17 * br, PALETTE_HEX["gelb"])
        L.rechteck(-10, boden, W + 10, H + 10, "#D8CFC8")
        if not am_rand: L.ellipse(cx, boden + 0.02 * bh, 0.55 * bw, 0.045 * bh, "#B9AEA7")
    elif name == "terrakotta":
        L = Leinwand(W, H, "#E0603F")
        L.rechteck(cx - 0.9 * bw, y0 + 0.35 * bh, cx + 0.9 * bw, boden + 0.1 * bh, "#F09A63", radius=0.12 * bw)
        L.rechteck(-10, boden, W + 10, H + 10, PALETTE_HEX["terrakotta"])
        if not am_rand: L.ellipse(cx, boden + 0.02 * bh, 0.55 * bw, 0.045 * bh, "#953A30")
    else:
        raise ValueError(f"Unbekannter Hintergrund: {name}")
    return L.img


def komposition(reg, W, H):
    """Setzt das Motiv groß und mittig auf den Boden. Berührt es oben/seitlich den Bildrand,
    bleibt der Originalausschnitt; berührt es nur unten, wird es am unteren Rand verankert."""
    h, w = reg.shape
    ys, xs = np.nonzero(reg)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rand = 3
    if x0 < rand or y0 < rand or x1 > w - rand:
        return np.array([[W / w, 0, 0], [0, H / h, 0]], np.float32)
    unten = y1 > h - rand
    s = min(0.70 * H / (y1 - y0), 0.80 * W / (x1 - x0))
    tx = W / 2 - s * (x0 + x1) / 2
    ty = H - s * y1 if unten else 0.89 * H - s * y1
    return np.array([[s, 0, tx], [0, s, ty]], np.float32)


HINTERGRUENDE = ["original", "petrol", "bogen", "sonne", "terrakotta"]


# --------------------------------------------------------------------------- Hauptablauf
def verarbeite(pfad, rect, hintergruende, format_name, dpi, a, ausgabe):
    print(f"> {pfad.name}")
    rgb = lade_bild(pfad)
    maske = freistellen(rgb, rect) if rect else None
    rgb, maske, ziel = zuschnitt(rgb, maske, format_name, dpi)

    h, w = rgb.shape[:2]
    s = a.arbeitsaufloesung / max(h, w)
    work = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]
    reg_s = (cv2.resize(maske.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST).astype(bool)
             if maske is not None else np.ones((wh, ww), bool))
    reg_b = ~reg_s
    v = a.vereinfachung
    n_px = wh * ww

    # Motiv: feinere Glättung, mehr Farben. Hintergrund: grob, wenige Farben.
    # Lokale Kontrastanhebung (CLAHE) für das Motiv: trennt z. B. dunkle Augen von dunkler Fellmaske.
    lab_w = cv2.cvtColor(work, cv2.COLOR_RGB2Lab)
    L8 = np.clip(lab_w[..., 0] * 2.55, 0, 255).astype(np.uint8)
    L_k = cv2.createCLAHE(clipLimit=a.kontrast, tileGridSize=(8, 8)).apply(L8).astype(np.float32) / 2.55
    gew = np.clip((45 - lab_w[..., 0]) / 30, 0, 1)  # nur dunkle Partien anheben, Fell bleibt ruhig
    lab_w[..., 0] = (1 - gew) * lab_w[..., 0] + gew * np.maximum(L_k, lab_w[..., 0])
    work_k = cv2.cvtColor(lab_w, cv2.COLOR_Lab2RGB)
    glatt_s = meanshift(work_k, int(10 * v), int(20 * v))
    lab_s = cv2.cvtColor(glatt_s, cv2.COLOR_RGB2Lab)
    labels = np.zeros((wh, ww), np.uint8)
    k_s = a.farben_motiv if maske is not None else a.farben_motiv + a.farben_hintergrund // 2
    z_s, l_s = quantisieren(lab_s[reg_s], k_s)
    farben = [stilisieren(z_s, a.stil * 0.8, fell=maske is not None)]
    labels[reg_s] = l_s
    # Detailfarben: Pixel, die stark von ihrer Flächenfarbe abweichen (Augen, Nase, Glanzlichter),
    # bekommen eigene Farben, damit sie nicht in großen Flächen verschwinden.
    lab_roh = cv2.cvtColor(cv2.bilateralFilter(work_k, 7, 0.1, 5), cv2.COLOR_RGB2Lab)
    abw = np.linalg.norm(lab_roh[reg_s] - z_s[l_s], axis=1)
    innen = cv2.erode(reg_s.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)[reg_s]
    sel = (abw > a.detail_schwelle) & innen  # Randbereich (Gras, Hintergrundreste) ausnehmen
    if a.farben_detail > 0 and sel.sum() > 200:
        z_d, l_d = quantisieren(lab_roh[reg_s][sel], a.farben_detail, seed=2)
        farben.append(stilisieren(z_d, a.stil * 0.4, detail=True))
        tmp = l_s.copy()
        tmp[sel] = l_d + k_s
        labels[reg_s] = tmp
        k_s += a.farben_detail
    ids_s = list(range(k_s))
    ids_b = []
    if maske is not None and reg_b.any():
        glatt_b = meanshift(cv2.GaussianBlur(work, (0, 0), 2.5 * v), int(20 * v), int(30 * v), scale=0.5)
        lab_b = cv2.cvtColor(glatt_b, cv2.COLOR_RGB2Lab)
        z_b, l_b = quantisieren(lab_b[reg_b], a.farben_hintergrund, seed=1)
        farben.append(stilisieren(z_b, a.stil))
        labels[reg_b] = l_b + k_s
        ids_b = list(range(k_s, k_s + a.farben_hintergrund))
    palette = np.concatenate(farben)
    palette = lab2rgb(palette)

    sig_s = 3.5 * v * a.arbeitsaufloesung / 1600
    sig_b = 5.0 * v * a.arbeitsaufloesung / 1600
    labels = flaechen_glaetten(labels, ids_s, reg_s, sig_s)
    labels = kleine_flaechen_aufloesen(labels, ids_s, reg_s, int(1.5e-4 * n_px * v))
    if ids_b:
        labels = flaechen_glaetten(labels, ids_b, reg_b, sig_b)
        labels = kleine_flaechen_aufloesen(labels, ids_b, reg_b, int(8e-4 * n_px * v))

    ausgabe.mkdir(parents=True, exist_ok=True)
    W, H = ziel
    for hg in hintergruende:
        if hg != "original" and maske is None:
            continue  # ohne Motiv gibt es nur den Originalhintergrund
        if hg == "original":
            lab_out = rendern(labels, len(palette), ziel)
            bild = palette[lab_out]
        else:
            lb = labels.copy()
            lb[reg_b] = 255
            # Motiv-Labels + ein Hintergrund-Label (Index k_s) gemeinsam rendern
            lb[lb == 255] = k_s
            lab_out = rendern(lb, k_s + 1, ziel, M=komposition(reg_s, W, H), rand_label=k_s)
            bild = palette[np.minimum(lab_out, len(palette) - 1)]
            ys, xs = np.nonzero(lab_out < k_s)
            bbox = (xs.min(), ys.min(), xs.max(), ys.max())
            hgbild = hintergrund(hg, W, H, bbox)
            bg = lab_out == k_s
            bild[bg] = hgbild[bg]
        out = ausgabe / f"{pfad.stem}_{hg}_{format_name}.png"
        Image.fromarray((np.clip(bild, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out, dpi=(dpi, dpi), optimize=True)
        print(f"  -> {out}  ({W}x{H} px)")


def main():
    p = argparse.ArgumentParser(description="Fotos in flächigen Illustrationsstil umwandeln.")
    p.add_argument("bilder", nargs="+", type=Path)
    p.add_argument("--hintergrund", nargs="+", default=["alle"],
                   help=f"Auswahl aus {', '.join(HINTERGRUENDE)} oder 'alle'")
    p.add_argument("--format", default="30x40", help=f"{', '.join(FORMATE_CM)} oder original")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--motive", type=Path, default=Path(__file__).with_name("motive.json"),
                   help="JSON: Dateiname -> Motivrechteck [x0,y0,x1,y1] relativ (0..1)")
    p.add_argument("--ausgabe", type=Path, default=Path("ausgabe"))
    p.add_argument("--farben-motiv", type=int, default=8)
    p.add_argument("--farben-hintergrund", type=int, default=7)
    p.add_argument("--farben-detail", type=int, default=4, help="Zusatzfarben für Augen/Nase/Glanzlichter")
    p.add_argument("--detail-schwelle", type=float, default=20.0, help="Farbabstand (Delta E) für Details")
    p.add_argument("--stil", type=float, default=0.55, help="0 = Originalfarben, 1 = volle Palette")
    p.add_argument("--vereinfachung", type=float, default=1.0, help=">1 gröber, <1 detailreicher")
    p.add_argument("--kontrast", type=float, default=3.0, help="lokale Kontrastanhebung im Motiv (0 = aus)")
    p.add_argument("--arbeitsaufloesung", type=int, default=1600)
    a = p.parse_args()

    if a.format != "original" and a.format not in FORMATE_CM:
        sys.exit(f"Unbekanntes Format {a.format}")
    hg = HINTERGRUENDE if "alle" in a.hintergrund else a.hintergrund
    motive = json.loads(a.motive.read_text()) if a.motive.exists() else {}
    for b in a.bilder:
        verarbeite(b, motive.get(b.stem), hg, a.format, a.dpi, a, a.ausgabe)


if __name__ == "__main__":
    main()
