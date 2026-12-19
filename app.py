import json
import re
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

try:
    from PIL import Image, ImageFilter, ImageOps
except ImportError:
    Image = None
    ImageFilter = None
    ImageOps = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except ImportError:
    pyzbar_decode = None

DB_PATH = Path("tickets_compras.db")


@dataclass
class LineaTicket:
    comercio: str
    fecha: str
    producto: str
    cantidad: float
    precio_unitario: float
    importe: float
    ean: Optional[str] = None


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS compras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            comercio TEXT NOT NULL,
            fecha TEXT NOT NULL,
            producto TEXT NOT NULL,
            ean TEXT,
            cantidad REAL NOT NULL,
            precio_unitario REAL NOT NULL,
            importe REAL NOT NULL,
            creado_en TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lista_compra (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item TEXT NOT NULL UNIQUE,
            comprado INTEGER NOT NULL DEFAULT 0,
            actualizado_en TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS catalogo_ean (
            ean TEXT PRIMARY KEY,
            item_lista TEXT,
            nombre_api TEXT,
            marca TEXT,
            cantidad_envase TEXT,
            ingredientes TEXT,
            alergenos TEXT,
            nutriscore TEXT,
            nutrientes_json TEXT,
            actualizado_en TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def normalizar_texto(texto: str) -> str:
    limpio = re.sub(r"^\s*[-*•\[\]xX\s]+", "", texto.strip())
    limpio = re.sub(r"\s+", " ", limpio.upper())
    limpio = re.sub(r"[^\w\s%/]", "", limpio).strip()
    return limpio


def leer_codigos_bytes(data: bytes) -> List[str]:
    if Image is None or pyzbar_decode is None:
        raise RuntimeError(
            "Falta pyzbar o libzbar0. Revisa requirements.txt y packages.txt."
        )
    img = ImageOps.exif_transpose(Image.open(BytesIO(data)))
    resultados = pyzbar_decode(img)
    if not resultados:
        gris = img.convert("L")
        resultados = pyzbar_decode(gris)
    codigos: List[str] = []
    for r in resultados:
        val = r.data.decode("utf-8", errors="ignore").strip()
        if val and val not in codigos:
            codigos.append(val)
    return codigos


def preprocesar_imagen_ticket(data: bytes, rotacion: int = 0) -> "Image.Image":
    if Image is None or ImageOps is None or ImageFilter is None:
        raise RuntimeError("Falta pillow en el entorno.")
    img = Image.open(BytesIO(data))
    # Corrige la orientación EXIF de las fotos sacadas con el móvil
    img = ImageOps.exif_transpose(img)
    if rotacion:
        img = img.rotate(-rotacion, expand=True)

    # Ajusta tamaño para que Tesseract lea texto nítido sin saturar memoria
    w, h = img.size
    if w > 1800:
        ratio = 1800 / float(w)
        img = img.resize((1800, int(h * ratio)), Image.Resampling.LANCZOS)
    elif w < 900:
        ratio = 1200 / float(w)
        img = img.resize((1200, int(h * ratio)), Image.Resampling.LANCZOS)

    gris = img.convert("L")
    gris = ImageOps.autocontrast(gris, cutoff=2)
    gris = gris.filter(ImageFilter.SHARPEN)
    return gris


def ocr_imagen_bytes(data: bytes, rotacion: int = 0) -> Tuple[str, "Image.Image"]:
    if pytesseract is None:
        raise RuntimeError("Falta pytesseract en el entorno.")
    img_proc = preprocesar_imagen_ticket(data, rotacion=rotacion)
    try:
        texto = pytesseract.image_to_string(
            img_proc, lang="spa", config="--oem 3 --psm 4"
        )
    except pytesseract.TesseractError:
        texto = pytesseract.image_to_string(img_proc, config="--oem 3 --psm 4")
    return texto, img_proc


def parsear_texto_ticket(
    texto: str, comercio: str, fecha: str
) -> List[LineaTicket]:
    comercio_norm = comercio.strip().upper()
    lineas_validas: List[LineaTicket] = []

    # Mercadona: "2 LECHE DESNATADA 0,95 1,90"
    patron_completo = re.compile(
        r"^(?P<cant>\d+(?:[.,]\d+)?)\s+(?P<prod>.+?)\s+(?P<p_ud>\d+[.,]\d{2})\s+(?P<imp>\d+[.,]\d{2})$"
    )
    # Hipercor / ECI: "PATATAS FRITAS 1 B 2,27"
    patron_hipercor = re.compile(
        r"^(?P<prod>.+?)\s+(?P<cant>\d+)\s+[ABCabc]\s+(?P<imp>\d+[.,]\d{2})$"
    )
    # Genérico: "PATATAS FRITAS 2,27"
    patron_simple = re.compile(r"^(?P<prod>.+?)\s+(?P<imp>\d+[.,]\d{2})$")

    ignorar = (
        "TOTAL",
        "SUBTOTAL",
        "TARJETA",
        "EFECTIVO",
        "CAMBIO",
        "IVA",
        "DESCUENTO",
        "BASE",
        "CUOTA",
        "PRECIO UNITARIO",
        "IMP ",
    )

    for raw_line in texto.splitlines():
        linea = raw_line.strip()
        if not linea:
            continue

        linea_up = linea.upper()
        if any(linea_up.startswith(p) or p in linea_up for p in ignorar):
            continue

        m_hip = patron_hipercor.match(linea)
        if m_hip:
            cant = float(m_hip.group("cant"))
            imp = float(m_hip.group("imp").replace(",", "."))
            p_ud = round(imp / cant, 2) if cant > 0 else imp
            prod = normalizar_texto(m_hip.group("prod"))
            if prod:
                lineas_validas.append(
                    LineaTicket(comercio_norm, fecha, prod, cant, p_ud, imp)
                )
            continue

        m = patron_completo.match(linea)
        if m:
            cant = float(m.group("cant").replace(",", "."))
            p_ud = float(m.group("p_ud").replace(",", "."))
            imp = float(m.group("imp").replace(",", "."))
            prod = normalizar_texto(m.group("prod"))
            if prod:
                lineas_validas.append(
                    LineaTicket(comercio_norm, fecha, prod, cant, p_ud, imp)
                )
            continue

        m2 = patron_simple.match(linea)
        if m2:
            imp = float(m2.group("imp").replace(",", "."))
            prod = normalizar_texto(m2.group("prod"))
            if prod:
                lineas_validas.append(
                    LineaTicket(comercio_norm, fecha, prod, 1.0, imp, imp)
                )

    return lineas_validas


def guardar_lineas(conn: sqlite3.Connection, lineas: List[LineaTicket]) -> int:
    if not lineas:
        return 0
    ahora = datetime.now().isoformat(timespec="seconds")
    conn.executemany(
        """
        INSERT INTO compras (comercio, fecha, producto, ean, cantidad, precio_unitario, importe, creado_en)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                l.comercio,
                l.fecha,
                l.producto,
                l.ean,
                l.cantidad,
                l.precio_unitario,
                l.importe,
                ahora,
            )
            for l in lineas
        ],
    )
    conn.commit()
    return len(lineas)


def importar_lista_keep_texto(conn: sqlite3.Connection, texto_keep: str) -> int:
    ahora = datetime.now().isoformat(timespec="seconds")
    añadidos = 0
    for raw in texto_keep.splitlines():
        linea = raw.strip()
        if not linea:
            continue
        comprado = 1 if re.match(r"^[-*•\s]*\[[xX]\]", linea) else 0
        item = normalizar_texto(linea)
        if not item:
            continue

        conn.execute(
            """
            INSERT INTO lista_compra (item, comprado, actualizado_en)
            VALUES (?, ?, ?)
            ON CONFLICT(item) DO UPDATE SET
                comprado = excluded.comprado,
                actualizado_en = excluded.actualizado_en
            """,
            (item, comprado, ahora),
        )
        añadidos += 1
    conn.commit()
    return añadidos


def reiniciar_marcas_lista(conn: sqlite3.Connection) -> None:
    ahora = datetime.now().isoformat(timespec="seconds")
    conn.execute("UPDATE lista_compra SET comprado = 0, actualizado_en = ?", (ahora,))
    conn.commit()


def borrar_lista_completa(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM lista_compra")
    conn.commit()


def marcar_comprados_desde_ticket(
    conn: sqlite3.Connection, lineas: List[LineaTicket]
) -> int:
    cur = conn.execute("SELECT id, item FROM lista_compra WHERE comprado = 0")
    pendientes = cur.fetchall()
    ahora = datetime.now().isoformat(timespec="seconds")
    nombres_ticket = [l.producto for l in lineas]
    marcados = 0
    for item_id, item_nombre in pendientes:
        if any(item_nombre in nt or nt in item_nombre for nt in nombres_ticket):
            conn.execute(
                "UPDATE lista_compra SET comprado = 1, actualizado_en = ? WHERE id = ?",
                (ahora, item_id),
            )
            marcados += 1
    conn.commit()
    return marcados


def consultar_open_food_facts(ean: str) -> Optional[Dict[str, Any]]:
    url = f"https://world.openfoodfacts.org/api/v2/product/{ean}.json"
    req = urllib.request.Request(
        url, headers={"User-Agent": "StreamlitComprasLocal/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    if data.get("status") != 1:
        return None

    prod = data.get("product", {})
    nutriments = prod.get("nutriments", {})
    return {
        "nombre": prod.get("product_name_es") or prod.get("product_name") or "",
        "marca": prod.get("brands") or "",
        "cantidad": prod.get("quantity") or "",
        "ingredientes": prod.get("ingredients_text_es")
        or prod.get("ingredients_text")
        or "",
        "alergenos": prod.get("allergens") or "",
        "nutriscore": (prod.get("nutriscore_grade") or "").upper(),
        "nutrientes": {
            "energia_kcal_100g": nutriments.get("energy-kcal_100g"),
            "grasas_100g": nutriments.get("fat_100g"),
            "azucares_100g": nutriments.get("sugars_100g"),
            "proteinas_100g": nutriments.get("proteins_100g"),
            "sal_100g": nutriments.get("salt_100g"),
        },
    }


def obtener_ficha_ean(
    conn: sqlite3.Connection, ean: str, refrescar: bool = False
) -> Dict[str, Any]:
    ean_limpio = re.sub(r"\D", "", ean)
    row = conn.execute(
        """
        SELECT ean, item_lista, nombre_api, marca, cantidad_envase, ingredientes, alergenos, nutriscore, nutrientes_json
        FROM catalogo_ean WHERE ean = ?
        """,
        (ean_limpio,),
    ).fetchone()
    if row and not refrescar:
        return {
            "ean": row[0],
            "item_lista": row[1],
            "nombre": row[2],
            "marca": row[3],
            "cantidad": row[4],
            "ingredientes": row[5],
            "alergenos": row[6],
            "nutriscore": row[7],
            "nutrientes": json.loads(row[8]) if row[8] else {},
        }

    api = consultar_open_food_facts(ean_limpio) or {}
    ahora = datetime.now().isoformat(timespec="seconds")
    item_previo = row[1] if row else None
    conn.execute(
        """
        INSERT INTO catalogo_ean (
            ean, item_lista, nombre_api, marca, cantidad_envase, ingredientes, alergenos, nutriscore, nutrientes_json, actualizado_en
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ean) DO UPDATE SET
            nombre_api = excluded.nombre_api,
            marca = excluded.marca,
            cantidad_envase = excluded.cantidad_envase,
            ingredientes = excluded.ingredientes,
            alergenos = excluded.alergenos,
            nutriscore = excluded.nutriscore,
            nutrientes_json = excluded.nutrientes_json,
            actualizado_en = excluded.actualizado_en
        """,
        (
            ean_limpio,
            item_previo,
            api.get("nombre", ""),
            api.get("marca", ""),
            api.get("cantidad", ""),
            api.get("ingredientes", ""),
            api.get("alergenos", ""),
            api.get("nutriscore", ""),
            json.dumps(api.get("nutrientes", {}), ensure_ascii=False),
            ahora,
        ),
    )
    conn.commit()
    return {
        "ean": ean_limpio,
        "item_lista": item_previo,
        "nombre": api.get("nombre", ""),
        "marca": api.get("marca", ""),
        "cantidad": api.get("cantidad", ""),
        "ingredientes": api.get("ingredientes", ""),
        "alergenos": api.get("alergenos", ""),
        "nutriscore": api.get("nutriscore", ""),
        "nutrientes": api.get("nutrientes", {}),
    }


def vincular_ean(conn: sqlite3.Connection, ean: str, item_lista: str) -> None:
    ean_limpio = re.sub(r"\D", "", ean)
    item_norm = normalizar_texto(item_lista)
    obtener_ficha_ean(conn, ean_limpio)
    ahora = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "UPDATE catalogo_ean SET item_lista = ?, actualizado_en = ? WHERE ean = ?",
        (item_norm, ahora, ean_limpio),
    )
    conn.execute(
        """
        INSERT INTO lista_compra (item, comprado, actualizado_en)
        VALUES (?, 0, ?)
        ON CONFLICT(item) DO NOTHING
        """,
        (item_norm, ahora),
    )
    conn.commit()


def marcar_ean_comprado(conn: sqlite3.Connection, ean: str) -> Dict[str, Any]:
    ficha = obtener_ficha_ean(conn, ean)
    item = ficha.get("item_lista")
    marcado = False
    if item:
        ahora = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "UPDATE lista_compra SET comprado = 1, actualizado_en = ? WHERE item = ?",
            (ahora, item),
        )
        conn.commit()
        marcado = True
    ficha["marcado"] = marcado
    return ficha


def _fmt_val(val: Any, unidad: str) -> str:
    if val is None or val == "":
        return "-"
    return f"{val} {unidad}"


def mostrar_ficha_bonita(
    conn: sqlite3.Connection, ficha: Dict[str, Any], ean_raw: str
) -> None:
    nombre = ficha.get("nombre") or "Producto sin nombre en catálogo"
    marca = ficha.get("marca") or "Marca no indicada"
    cantidad = ficha.get("cantidad") or "-"
    ean = ficha.get("ean") or "-"
    item_lista = ficha.get("item_lista")
    marcado = ficha.get("marcado", False)
    nutriscore = (ficha.get("nutriscore") or "").upper()
    alergenos = (ficha.get("alergenos") or "").strip()
    ingredientes = (ficha.get("ingredientes") or "").strip()
    nut = ficha.get("nutrientes") or {}

    colores_ns = {
        "A": "#038141",
        "B": "#85BB2F",
        "C": "#FECB02",
        "D": "#EE8100",
        "E": "#E63E11",
    }
    badge_ns = ""
    if nutriscore in colores_ns:
        color = colores_ns[nutriscore]
        badge_ns = (
            f'<span style="background:{color};color:#fff;padding:3px 9px;'
            f'border-radius:999px;font-weight:700;font-size:0.78rem;">'
            f'Nutri-Score {nutriscore}</span>'
        )

    estado_lista = (
        f'<span style="color:#22c55e;font-weight:600;">✅ Marcado: {item_lista}</span>'
        if marcado and item_lista
        else (
            f'<span style="color:#f59e0b;font-weight:600;">🔗 Vinculado a: {item_lista}</span>'
            if item_lista
            else '<span style="color:#9ca3af;">ℹ️ Aún sin vincular a la lista</span>'
        )
    )

    items_nut = [
        ("Energía", _fmt_val(nut.get("energia_kcal_100g"), "kcal")),
        ("Grasas", _fmt_val(nut.get("grasas_100g"), "g")),
        ("Azúcares", _fmt_val(nut.get("azucares_100g"), "g")),
        ("Proteínas", _fmt_val(nut.get("proteinas_100g"), "g")),
        ("Sal", _fmt_val(nut.get("sal_100g"), "g")),
    ]
    tarjetas_nut = "".join(
        f'<div style="background:#12141b;border:1px solid #262a36;border-radius:10px;padding:8px 10px;">'
        f'<div style="font-size:0.72rem;color:#9ca3af;">{etiqueta}</div>'
        f'<div style="font-size:0.98rem;font-weight:700;color:#f3f4f6;margin-top:2px;">{valor}</div>'
        f"</div>"
        for etiqueta, valor in items_nut
    )

    st.markdown(
        f"""
        <div style="background:#1a1c24;border:1px solid #2e3240;border-radius:14px;padding:14px 16px;margin:8px 0 12px 0;">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;">
                <div>
                    <div style="font-size:1.08rem;font-weight:700;color:#f3f4f6;">{nombre}</div>
                    <div style="font-size:0.8rem;color:#9ca3af;margin-top:2px;">{marca} · {cantidad} · EAN {ean}</div>
                </div>
                <div>{badge_ns}</div>
            </div>
            <div style="margin-top:8px;font-size:0.82rem;">{estado_lista}</div>
            <div style="margin-top:12px;font-size:0.78rem;font-weight:600;color:#cbd5e1;">Nutrientes (100 g / ml)</div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(92px,1fr));gap:8px;margin-top:6px;">
                {tarjetas_nut}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if alergenos:
        st.warning(f"**Alérgenos:** {alergenos.replace('en:', '').replace('es:', '')}")

    if ingredientes:
        st.markdown("**Ingredientes**")
        st.caption(ingredientes)

    with st.expander("Opciones avanzadas (JSON / refrescar API)"):
        if st.button("Refrescar desde Open Food Facts", key=f"ref_{ean}"):
            ficha_ref = obtener_ficha_ean(conn, ean_raw, refrescar=True)
            st.success("Ficha actualizada desde la API.")
            st.json(ficha_ref)
        else:
            st.json(ficha)


st.set_page_config(page_title="Tickets y Lista", layout="wide")
st.title("Control de Tickets y Lista (Mercadona / Hipercor)")

conn = init_db()

tab_tickets, tab_ean, tab_lista, tab_evol = st.tabs(
    ["Ticket OCR", "Código EAN", "Lista Keep", "Evolución"]
)

with tab_tickets:
    col1, col2 = st.columns(2)
    comercio = col1.selectbox("Comercio", ["Mercadona", "Hipercor"])
    fecha_ticket = col2.date_input("Fecha", value=datetime.now().date()).strftime(
        "%Y-%m-%d"
    )

    foto_ticket = st.camera_input("Sacar foto al ticket") or st.file_uploader(
        "O subir imagen de ticket", type=["jpg", "jpeg", "png", "webp"]
    )
    rotacion = st.selectbox("Rotar imagen si sale tumbada", [0, 90, 180, 270], index=0)

    texto_ocr = ""
    if foto_ticket is not None:
        try:
            texto_ocr, img_proc = ocr_imagen_bytes(
                foto_ticket.getvalue(), rotacion=rotacion
            )
            with st.expander("Ver imagen procesada para OCR"):
                st.image(img_proc, use_container_width=True)
        except Exception as exc:
            st.warning(f"OCR no disponible aquí: {exc}")

    texto_editado = st.text_area(
        "Revisa o pega líneas del ticket", value=texto_ocr, height=220
    )
    if st.button("Guardar ticket y marcar lista", type="primary"):
        lineas = parsear_texto_ticket(texto_editado, comercio, fecha_ticket)
        n = guardar_lineas(conn, lineas)
        m = marcar_comprados_desde_ticket(conn, lineas)
        st.success(f"Guardadas {n} líneas. Marcados {m} ítems en la lista.")

with tab_ean:
    st.subheader("Escáner de código de barras")
    foto_ean = st.camera_input("Haz foto al código de barras") or st.file_uploader(
        "O sube una foto del código", type=["jpg", "jpeg", "png", "webp"], key="ean_file"
    )
    ean_detectado = ""
    if foto_ean is not None:
        try:
            codigos = leer_codigos_bytes(foto_ean.getvalue())
            if codigos:
                ean_detectado = codigos[0]
                st.success(f"Código detectado: {ean_detectado}")
            else:
                st.warning("No se ha detectado ningún código en la foto. Prueba más cerca y con buena luz.")
        except Exception as exc:
            st.error(f"Error al leer el código: {exc}")

    ean_input = st.text_input(
        "EAN / código de barras", value=ean_detectado, placeholder="8480000123456"
    )
    if st.button("Consultar ficha y marcar", type="primary"):
        if ean_input.strip():
            ficha = marcar_ean_comprado(conn, ean_input)
            mostrar_ficha_bonita(conn, ficha, ean_input)

    items_actuales = [
        r[0] for r in conn.execute("SELECT item FROM lista_compra ORDER BY item").fetchall()
    ]
    with st.expander("Vincular este código a tu lista"):
        item_vinc = st.selectbox("Ítem de la lista", [""] + items_actuales)
        if st.button("Guardar vínculo") and ean_input.strip() and item_vinc:
            vincular_ean(conn, ean_input, item_vinc)
            st.success(f"EAN {ean_input} vinculado a {item_vinc}.")

with tab_lista:
    archivo_txt = st.file_uploader("O sube un archivo .txt con tu lista", type=["txt"])
    texto_inicial = ""
    if archivo_txt is not None:
        texto_inicial = archivo_txt.getvalue().decode("utf-8", errors="ignore")

    texto_keep = st.text_area(
        "Pega aquí tu lista de Keep",
        value=texto_inicial,
        placeholder="- [ ] Leche desnatada sin lactosa\n- [ ] Aceite oliva virgen",
        height=140,
    )
    if st.button("Importar / actualizar lista", type="primary"):
        añadidos = importar_lista_keep_texto(conn, texto_keep)
        st.success(f"Procesados {añadidos} ítems.")
        st.rerun()

    c_rst, c_del = st.columns(2)
    if c_rst.button("Reiniciar marcas (a 0)"):
        reiniciar_marcas_lista(conn)
        st.success("Todas las marcas han vuelto a 0.")
        st.rerun()
    if c_del.button("Borrar lista completa"):
        borrar_lista_completa(conn)
        st.warning("Lista borrada. Los vínculos EAN se mantienen.")
        st.rerun()

    df_lista = pd.read_sql_query(
        "SELECT item, comprado, actualizado_en FROM lista_compra ORDER BY comprado ASC, item ASC",
        conn,
    )
    st.dataframe(df_lista, use_container_width=True)

with tab_evol:
    com_ev = st.selectbox("Comercio para evolución", ["Mercadona", "Hipercor"], key="ev_com")
    df_ev = pd.read_sql_query(
        """
        SELECT fecha, producto, cantidad, precio_unitario, importe
        FROM compras
        WHERE comercio = ?
        ORDER BY fecha ASC, id ASC
        """,
        conn,
        params=(com_ev.upper(),),
    )
    if df_ev.empty:
        st.info("Todavía no hay compras guardadas para este comercio.")
    else:
        productos = sorted(df_ev["producto"].unique().tolist())
        sel = st.selectbox("Producto", productos)
        sub = df_ev[df_ev["producto"] == sel]
        st.line_chart(sub.set_index("fecha")["precio_unitario"])
        st.dataframe(sub, use_container_width=True)
