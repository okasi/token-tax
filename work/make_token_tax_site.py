import json
from pathlib import Path

import tiktoken


OUT = Path("outputs/token-tax.html")

ENCODING = "o200k_base"

TEXTS = [
    {
        "language": "English",
        "group": "Original",
        "published_tokens": 105,
        "text": "One morning, when Gregor Samsa woke from troubled dreams, he found himself transformed in his bed into a horrible vermin. He lay on his armour-like back, and if he lifted his head a little he could see his brown belly, slightly domed and divided by arches into stiff sections. The bedding was hardly able to cover it and seemed ready to slide off any moment. His many legs, pitifully thin compared with the size of the rest of him, waved about helplessly as he looked.",
    },
    {
        "language": "Spanish",
        "group": "Original",
        "published_tokens": 137,
        "text": "Una mañana, cuando Gregor Samsa despertó de unos sueños inquietos, se encontró transformado en su cama en un horrible bicho. Yacía sobre su espalda parecida a una armadura, y si levantaba un poco la cabeza podía ver su vientre marrón, ligeramente abombado y dividido por arcos en secciones rígidas. La ropa de cama apenas podía cubrirlo y parecía lista para deslizarse en cualquier momento. Sus muchas patas, lastimosamente delgadas en comparación con el tamaño del resto de él, se agitaban impotentes mientras miraba.",
    },
    {
        "language": "French",
        "group": "Original",
        "published_tokens": 138,
        "text": "Un matin, alors que Gregor Samsa se réveillait de rêves troublés, il se retrouva transformé dans son lit en une horrible vermine. Il était allongé sur son dos en forme d'armure, et s'il relevait un peu la tête, il pouvait voir son ventre brun, légèrement bombé et divisé par des arceaux en sections raides. La literie était à peine capable de le couvrir et semblait prête à glisser à tout moment. Ses nombreuses jambes, pitoyablement maigres par rapport à la taille du reste de lui, s'agitaient impuissantes tandis qu'il regardait.",
    },
    {
        "language": "German",
        "group": "Original",
        "published_tokens": 138,
        "text": "Eines Morgens, als Gregor Samsa aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheuren Ungeziefer verwandelt. Er lag auf seinem panzerartigen Rücken, und wenn er den Kopf ein wenig hob, konnte er seinen braunen Bauch sehen, leicht gewölbt und durch Bögen in steife Abschnitte geteilt. Die Bettdecke konnte ihn kaum bedecken und schien jeden Augenblick herabzugleiten. Seine vielen Beine, kläglich dünn im Vergleich zur Größe des übrigen Körpers, ruderten hilflos, während er hinsah.",
    },
    {
        "language": "Dutch",
        "group": "Original",
        "published_tokens": 144,
        "text": "Op een ochtend, toen Gregor Samsa uit onrustige dromen ontwaakte, merkte hij dat hij in zijn bed was veranderd in een afschuwelijk ongedierte. Hij lag op zijn pantserachtige rug, en als hij zijn hoofd een beetje optilde, kon hij zijn bruine buik zien, licht gewelfd en door bogen verdeeld in stijve delen. Het beddengoed kon hem nauwelijks bedekken en leek elk moment weg te kunnen glijden. Zijn vele poten, jammerlijk dun vergeleken met de grootte van de rest van hem, zwaaiden hulpeloos terwijl hij keek.",
    },
    {
        "language": "Norwegian",
        "group": "Original",
        "published_tokens": 157,
        "text": "En morgen, da Gregor Samsa våknet fra urolige drømmer, fant han seg forvandlet i sengen sin til et fryktelig skadedyr. Han lå på sin panserlignende rygg, og hvis han løftet litt på hodet kunne han se den brune magen hans, lett hvelvet og delt av buer i stive partier. Sengetøyet var knapt så vidt å dekke ham og virket klar til å gli av når som helst. De mange bena hans, ynkelig tynne sammenlignet med størrelsen på resten av ham, vinket hjelpeløst mens han så ut.",
    },
    {
        "language": "Hungarian",
        "group": "Original",
        "published_tokens": 164,
        "text": "Egy reggel, amikor Gregor Samsa nyugtalan álmokból ébredt, azt vette észre, hogy az ágyában szörnyű féreggé változott. Páncélszerű hátán feküdt, és ha kissé felemelte a fejét, láthatta barna hasát, amely enyhén domborodott, és ívek merev szakaszokra osztották. Az ágynemű alig tudta betakarni, és úgy tűnt, bármelyik pillanatban lecsúszik róla. Sok lába, a teste többi részének méretéhez képest szánalmasan vékony, tehetetlenül kapálózott, miközben nézte.",
    },
    {
        "language": "Arabic",
        "group": "Original",
        "published_tokens": 286,
        "dir": "rtl",
        "text": "في صباح أحد الأيام، عندما استيقظ غريغور سامسا من أحلام مضطربة، وجد نفسه قد تحول في سريره إلى حشرة مروعة. كان مستلقياً على ظهره الشبيه بالدرع، وإذا رفع رأسه قليلاً استطاع أن يرى بطنه البني، محدباً قليلاً ومقسماً بأقواس إلى أقسام صلبة. كان الغطاء بالكاد قادراً على تغطيته وبدا مستعداً للانزلاق في أي لحظة. كانت أرجله الكثيرة، النحيلة على نحو يثير الشفقة مقارنة بحجم بقية جسده، تلوح بعجز بينما كان ينظر.",
    },
    {
        "language": "Swedish",
        "group": "Added",
        "published_tokens": None,
        "text": "En morgon, när Gregor Samsa vaknade ur oroliga drömmar, fann han sig själv förvandlad i sin säng till en hemsk ohyra. Han låg på sin pansarliknande rygg, och om han lyfte huvudet lite kunde han se sin bruna buk, lätt välvd och delad av bågar i stela sektioner. Täcket kunde knappt täcka den och verkade redo att glida av när som helst. Hans många ben, förtvivlat tunna jämfört med storleken på resten av honom, viftade hjälplöst medan han såg på.",
    },
    {
        "language": "Turkish",
        "group": "Added",
        "published_tokens": None,
        "text": "Bir sabah Gregor Samsa huzursuz düşlerden uyandığında, kendisini yatağında korkunç bir haşereye dönüşmüş halde buldu. Zırhı andıran sırtının üzerinde yatıyordu; başını biraz kaldırsa, kahverengi, hafifçe kubbeleşmiş ve sert bölümlere ayrılmış kemerlerle çizgilenmiş karnını görebiliyordu. Yorgan onu zar zor örtebiliyor ve her an kayıp gidecek gibi duruyordu. Vücudunun geri kalanına göre acınacak kadar ince olan pek çok bacağı, o bakarken çaresizce sallanıyordu.",
    },
    {
        "language": "Indonesian",
        "group": "Added",
        "published_tokens": None,
        "text": "Suatu pagi, ketika Gregor Samsa terbangun dari mimpi-mimpi yang gelisah, ia mendapati dirinya telah berubah di tempat tidurnya menjadi seekor serangga yang mengerikan. Ia berbaring di atas punggungnya yang seperti zirah, dan jika ia mengangkat kepalanya sedikit, ia bisa melihat perutnya yang cokelat, agak cembung dan terbagi oleh lengkungan menjadi bagian-bagian kaku. Selimutnya nyaris tidak mampu menutupinya dan tampak siap meluncur lepas kapan saja. Banyak kakinya, yang sangat kurus dibandingkan dengan ukuran bagian tubuhnya yang lain, melambai-lambai tak berdaya saat ia memandang.",
    },
    {
        "language": "Chinese",
        "group": "Added",
        "published_tokens": None,
        "text": "一天早晨，格里高尔·萨姆沙从不安的梦中醒来，发现自己在床上变成了一只可怕的害虫。他躺在盔甲般的背上，如果稍微抬起头，就能看见自己棕色的肚子，微微隆起，并被弧形分成僵硬的几段。被褥几乎盖不住他，看起来随时都会滑落。他那许多条腿，与身体其余部分相比可怜地细小，在他注视时无助地挥动着。",
    },
]

CODE_LOCALES = [
    {
        "language": "English",
        "group": "Original",
        "type_name": "TokenRow",
        "rows_var": "rows",
        "row_var": "row",
        "language_prop": "language",
        "tokens_prop": "tokens",
        "characters_prop": "characters",
        "density_prop": "tokensPer100",
        "note_prop": "note",
        "function_name": "rankByDensity",
        "comment": "Compare token density for three languages.",
        "names": ["English", "Swedish", "Chinese"],
        "notes": ["baseline", "northern sample", "compact writing"],
    },
    {
        "language": "Spanish",
        "group": "Original",
        "type_name": "FilaTokens",
        "rows_var": "filas",
        "row_var": "fila",
        "language_prop": "idioma",
        "tokens_prop": "tokens",
        "characters_prop": "caracteres",
        "density_prop": "tokensPor100",
        "note_prop": "nota",
        "function_name": "ordenarPorDensidad",
        "comment": "Compara la densidad de tokens en tres idiomas.",
        "names": ["inglés", "sueco", "chino"],
        "notes": ["base", "muestra nórdica", "escritura compacta"],
    },
    {
        "language": "French",
        "group": "Original",
        "type_name": "LigneJetons",
        "rows_var": "lignes",
        "row_var": "ligne",
        "language_prop": "langue",
        "tokens_prop": "jetons",
        "characters_prop": "caracteres",
        "density_prop": "jetonsPour100",
        "note_prop": "note",
        "function_name": "classerParDensite",
        "comment": "Compare la densité des jetons dans trois langues.",
        "names": ["anglais", "suédois", "chinois"],
        "notes": ["base", "exemple nordique", "écriture compacte"],
    },
    {
        "language": "German",
        "group": "Original",
        "type_name": "TokenZeile",
        "rows_var": "zeilen",
        "row_var": "zeile",
        "language_prop": "sprache",
        "tokens_prop": "tokens",
        "characters_prop": "zeichen",
        "density_prop": "tokensPro100",
        "note_prop": "hinweis",
        "function_name": "nachDichteSortieren",
        "comment": "Vergleicht die Tokendichte in drei Sprachen.",
        "names": ["Englisch", "Schwedisch", "Chinesisch"],
        "notes": ["Basis", "nordisches Beispiel", "kompakte Schrift"],
    },
    {
        "language": "Dutch",
        "group": "Original",
        "type_name": "TokenRij",
        "rows_var": "rijen",
        "row_var": "rij",
        "language_prop": "taal",
        "tokens_prop": "tokens",
        "characters_prop": "tekens",
        "density_prop": "tokensPer100",
        "note_prop": "notitie",
        "function_name": "sorteerOpDichtheid",
        "comment": "Vergelijk de tokendichtheid in drie talen.",
        "names": ["Engels", "Zweeds", "Chinees"],
        "notes": ["basis", "noordelijk voorbeeld", "compact schrift"],
    },
    {
        "language": "Norwegian",
        "group": "Original",
        "type_name": "TokenRad",
        "rows_var": "rader",
        "row_var": "rad",
        "language_prop": "sprak",
        "tokens_prop": "tokens",
        "characters_prop": "tegn",
        "density_prop": "tokensPer100",
        "note_prop": "merknad",
        "function_name": "sorterEtterTetthet",
        "comment": "Sammenlign tokentetthet i tre språk.",
        "names": ["engelsk", "svensk", "kinesisk"],
        "notes": ["grunnlag", "nordisk eksempel", "kompakt skrift"],
    },
    {
        "language": "Hungarian",
        "group": "Original",
        "type_name": "TokenSor",
        "rows_var": "sorok",
        "row_var": "sor",
        "language_prop": "nyelv",
        "tokens_prop": "tokenek",
        "characters_prop": "karakterek",
        "density_prop": "token100",
        "note_prop": "megjegyzes",
        "function_name": "surusegSzerintRendez",
        "comment": "Három nyelv tokensűrűségét hasonlítja össze.",
        "names": ["angol", "svéd", "kínai"],
        "notes": ["alap", "északi minta", "tömör írás"],
    },
    {
        "language": "Arabic",
        "group": "Original",
        "type_name": "صف_رموز",
        "rows_var": "الصفوف",
        "row_var": "صف",
        "language_prop": "اللغة",
        "tokens_prop": "الرموز",
        "characters_prop": "الأحرف",
        "density_prop": "رموز_لكل_100",
        "note_prop": "ملاحظة",
        "function_name": "رتب_حسب_الكثافة",
        "comment": "قارن كثافة الرموز في ثلاث لغات.",
        "names": ["الإنجليزية", "السويدية", "الصينية"],
        "notes": ["الأساس", "عينة شمالية", "كتابة مكثفة"],
    },
    {
        "language": "Swedish",
        "group": "Added",
        "type_name": "TokenRad",
        "rows_var": "rader",
        "row_var": "rad",
        "language_prop": "sprak",
        "tokens_prop": "token",
        "characters_prop": "tecken",
        "density_prop": "tokenPer100",
        "note_prop": "kommentar",
        "function_name": "sorteraEfterTathet",
        "comment": "Jämför tokentäthet i tre språk.",
        "names": ["engelska", "svenska", "kinesiska"],
        "notes": ["bas", "nordiskt exempel", "kompakt skrift"],
    },
    {
        "language": "Turkish",
        "group": "Added",
        "type_name": "BelirtecSatiri",
        "rows_var": "satirlar",
        "row_var": "satir",
        "language_prop": "dil",
        "tokens_prop": "belirtecler",
        "characters_prop": "karakterler",
        "density_prop": "yuzKarakterdeBelirtec",
        "note_prop": "not_",
        "function_name": "yogunlugaGoreSirala",
        "comment": "Üç dilde belirteç yoğunluğunu karşılaştırır.",
        "names": ["İngilizce", "İsveççe", "Çince"],
        "notes": ["temel", "kuzey örneği", "yoğun yazı"],
    },
    {
        "language": "Indonesian",
        "group": "Added",
        "type_name": "BarisToken",
        "rows_var": "baris",
        "row_var": "item",
        "language_prop": "bahasa",
        "tokens_prop": "token",
        "characters_prop": "karakter",
        "density_prop": "tokenPer100",
        "note_prop": "catatan",
        "function_name": "urutkanMenurutKepadatan",
        "comment": "Bandingkan kepadatan token dalam tiga bahasa.",
        "names": ["Inggris", "Swedia", "Mandarin"],
        "notes": ["dasar", "contoh Nordik", "tulisan padat"],
    },
    {
        "language": "Chinese",
        "group": "Added",
        "type_name": "标记行",
        "rows_var": "行",
        "row_var": "项",
        "language_prop": "语言",
        "tokens_prop": "标记",
        "characters_prop": "字符",
        "density_prop": "每百字符标记",
        "note_prop": "说明",
        "function_name": "按密度排序",
        "comment": "比较三种语言的标记密度。",
        "names": ["英语", "瑞典语", "中文"],
        "notes": ["基准", "北欧样本", "紧凑文字"],
    },
]

CODE_COUNTS = [
    {"tokens": 103, "characters": 468},
    {"tokens": 134, "characters": 446},
    {"tokens": 130, "characters": 140},
]


def quoted(value):
    return json.dumps(value, ensure_ascii=False)


def code_rows(locale):
    rows = []
    for name, note, counts in zip(locale["names"], locale["notes"], CODE_COUNTS):
        rows.append(
            {
                locale["language_prop"]: name,
                locale["tokens_prop"]: counts["tokens"],
                locale["characters_prop"]: counts["characters"],
                locale["note_prop"]: note,
            }
        )
    return rows


def build_typescript_text(locale):
    rows = code_rows(locale)
    row_lines = []
    for row in rows:
        row_lines.append(
            "  { "
            f"{locale['language_prop']}: {quoted(row[locale['language_prop']])}, "
            f"{locale['tokens_prop']}: {row[locale['tokens_prop']]}, "
            f"{locale['characters_prop']}: {row[locale['characters_prop']]}, "
            f"{locale['note_prop']}: {quoted(row[locale['note_prop']])} "
            "},"
        )

    row_lines_text = "\n".join(row_lines)
    return f"""// {locale['comment']}
type {locale['type_name']} = {{
  {locale['language_prop']}: string;
  {locale['tokens_prop']}: number;
  {locale['characters_prop']}: number;
  {locale['note_prop']}: string;
}};

const {locale['rows_var']}: {locale['type_name']}[] = [
{row_lines_text}
];

export function {locale['function_name']}({locale['rows_var']}: {locale['type_name']}[]) {{
  return {locale['rows_var']}
    .map(({locale['row_var']}) => ({{
      ...{locale['row_var']},
      {locale['density_prop']}: ({locale['row_var']}.{locale['tokens_prop']} / {locale['row_var']}.{locale['characters_prop']}) * 100,
    }}))
    .sort((a, b) => b.{locale['density_prop']} - a.{locale['density_prop']});
}}

console.table({locale['function_name']}({locale['rows_var']}));"""


def build_python_text(locale):
    rows = code_rows(locale)
    row_lines = []
    for row in rows:
        row_lines.append(
            f"    {locale['type_name']}("
            f"{quoted(row[locale['language_prop']])}, "
            f"{row[locale['tokens_prop']]}, "
            f"{row[locale['characters_prop']]}, "
            f"{quoted(row[locale['note_prop']])}"
            "),"
        )

    row_lines_text = "\n".join(row_lines)
    return f"""# {locale['comment']}
from dataclasses import dataclass


@dataclass(frozen=True)
class {locale['type_name']}:
    {locale['language_prop']}: str
    {locale['tokens_prop']}: int
    {locale['characters_prop']}: int
    {locale['note_prop']}: str


{locale['rows_var']} = [
{row_lines_text}
]


def {locale['function_name']}({locale['rows_var']}):
    return sorted(
        (
            {{
                {quoted(locale['language_prop'])}: {locale['row_var']}.{locale['language_prop']},
                {quoted(locale['tokens_prop'])}: {locale['row_var']}.{locale['tokens_prop']},
                {quoted(locale['characters_prop'])}: {locale['row_var']}.{locale['characters_prop']},
                {quoted(locale['density_prop'])}: {locale['row_var']}.{locale['tokens_prop']} / {locale['row_var']}.{locale['characters_prop']} * 100,
                {quoted(locale['note_prop'])}: {locale['row_var']}.{locale['note_prop']},
            }}
            for {locale['row_var']} in {locale['rows_var']}
        ),
        key=lambda {locale['row_var']}: {locale['row_var']}[{quoted(locale['density_prop'])}],
        reverse=True,
    )


for {locale['row_var']} in {locale['function_name']}({locale['rows_var']}):
    print({locale['row_var']}[{quoted(locale['language_prop'])}], format({locale['row_var']}[{quoted(locale['density_prop'])}], ".2f"))"""


def build_code_items(kind):
    text_builder = build_typescript_text if kind == "typescript" else build_python_text
    group = "TypeScript" if kind == "typescript" else "Python"
    return [
        {
            "language": locale["language"],
            "group": group,
            "text": text_builder(locale),
        }
        for locale in CODE_LOCALES
    ]

PASSAGES = [
    {
        "id": "current",
        "label": "Current",
        "items": TEXTS,
        "baseline": "English",
    },
    {
        "id": "typescript",
        "label": "TypeScript",
        "items": build_code_items("typescript"),
        "baseline": "English",
    },
    {
        "id": "python",
        "label": "Python",
        "items": build_code_items("python"),
        "baseline": "English",
    },
]


def token_segments(encoding, text):
    pieces = []
    pending = bytearray()
    pending_ids = []

    for token_id in encoding.encode(text):
        token_bytes = encoding.decode_single_token_bytes(token_id)
        pending.extend(token_bytes)
        pending_ids.append(token_id)

        try:
            token_text = pending.decode("utf-8")
        except UnicodeDecodeError:
            continue

        pieces.append(
            {
                "text": token_text,
                "ids": pending_ids.copy(),
                "tokenCount": len(pending_ids),
            }
        )
        pending.clear()
        pending_ids.clear()

    if pending:
        pieces.append(
            {
                "text": pending.decode("utf-8", errors="replace"),
                "ids": pending_ids.copy(),
                "tokenCount": len(pending_ids),
            }
        )

    return pieces


def build_items(encoding, rows, baseline_language):
    baseline = next(
        (row for row in rows if row["language"] == baseline_language),
        rows[0],
    )
    baseline_tokens = len(encoding.encode(baseline["text"]))
    baseline_rate = baseline_tokens / len(baseline["text"])

    items = []
    for row in rows:
        token_ids = encoding.encode(row["text"])
        segments = token_segments(encoding, row["text"])
        sample_tokens = len(token_ids)
        chars = len(row["text"])
        items.append(
            {
                "language": row["language"],
                "group": row["group"],
                "dir": row.get("dir", "ltr"),
                "sampleTokens": sample_tokens,
                "characters": chars,
                "tokensPer100": round((sample_tokens / chars) * 100, 2),
                "multiplier": round((sample_tokens / chars) / baseline_rate, 2),
                "text": row["text"],
                "segments": segments,
            }
        )
    return items


def build_data():
    encoding = tiktoken.get_encoding(ENCODING)
    data = []
    for passage in PASSAGES:
        items = build_items(encoding, passage["items"], passage["baseline"])
        data.append(
            {
                "id": passage["id"],
                "label": passage["label"],
                "items": items,
            }
        )
    return data


def render():
    data = build_data()
    page_data = json.dumps(data, ensure_ascii=False)

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Token Tax</title>
  <style>
    :root {{
      --bg: #f7f7f2;
      --ink: #171717;
      --muted: #62645f;
      --line: #d9d9cf;
      --panel: #ffffff;
      --blue: #b9e6f2;
      --green: #c9efc7;
      --yellow: #f7dfa8;
      --red: #f4b5b5;
      --purple: #d8c9f4;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}

    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px 18px 44px;
    }}

    h1 {{
      margin: 0;
      font-size: clamp(2rem, 5vw, 4.5rem);
      line-height: .95;
      letter-spacing: 0;
      font-weight: 500;
    }}

    h2 {{
      margin: 0 0 14px;
      font-size: 1.15rem;
      letter-spacing: 0;
    }}

    p {{
      max-width: 820px;
      margin: 14px 0 0;
      color: var(--muted);
    }}

    a {{ color: inherit; }}

    .hero {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 20px;
      align-items: end;
      margin-bottom: 26px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 20px;
    }}

    .meta {{
      color: var(--muted);
      font-size: .9rem;
      text-align: right;
      white-space: nowrap;
    }}

    .comparison {{
      margin: 26px 0;
      padding: 18px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}

    .passage-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 0 0 22px;
    }}

    .passage-tabs button {{
      min-width: 132px;
      text-align: center;
    }}

    .bars {{
      display: grid;
      gap: 8px;
    }}

    .bar-row {{
      display: grid;
      grid-template-columns: 112px minmax(0, 1fr) 72px;
      gap: 10px;
      align-items: center;
      font-size: .94rem;
    }}

    .bar-label {{
      font-weight: 650;
    }}

    .bar-track {{
      height: 16px;
      background: #eeeeea;
      border-radius: 999px;
      overflow: hidden;
    }}

    .bar-fill {{
      height: 100%;
      background: #202020;
      border-radius: inherit;
    }}

    .bar-value {{
      color: var(--muted);
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}

    .app {{
      display: grid;
      grid-template-columns: 260px minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }}

    .language-list {{
      display: grid;
      gap: 6px;
      position: sticky;
      top: 18px;
    }}

    button {{
      appearance: none;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 8px;
      padding: 10px 12px;
      text-align: left;
      font: inherit;
      cursor: pointer;
    }}

    button[aria-selected="true"] {{
      border-color: #171717;
      box-shadow: inset 4px 0 0 #171717;
    }}

    .button-meta {{
      display: block;
      margin-top: 2px;
      color: var(--muted);
      font-size: .8rem;
      font-variant-numeric: tabular-nums;
    }}

    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }}

    .panel-head {{
      background: #deded8;
      padding: 24px 28px 22px;
    }}

    .language-title {{
      margin: 0;
      font-size: clamp(2.4rem, 7vw, 5rem);
      line-height: .95;
      font-weight: 400;
    }}

    .stats {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      padding: 22px 28px;
      border-bottom: 1px solid var(--line);
    }}

    .stat-name {{
      color: var(--muted);
      font-weight: 700;
      font-size: .9rem;
    }}

    .stat-value {{
      display: block;
      margin-top: 2px;
      font-size: 2rem;
      line-height: 1;
      font-variant-numeric: tabular-nums;
    }}

    .token-box {{
      margin: 22px 28px 10px;
      padding: 14px;
      background: #f6f6f6;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
      font-size: 1.08rem;
      line-height: 1.8;
      overflow-wrap: anywhere;
    }}

    .token {{
      padding: 2px 0;
      white-space: pre-wrap;
    }}

    .token:nth-child(5n + 1) {{ background: var(--purple); }}
    .token:nth-child(5n + 2) {{ background: var(--green); }}
    .token:nth-child(5n + 3) {{ background: var(--yellow); }}
    .token:nth-child(5n + 4) {{ background: var(--red); }}
    .token:nth-child(5n + 5) {{ background: var(--blue); }}

    .text-box {{
      margin: 0 28px 26px;
      color: var(--muted);
      font-size: .92rem;
      white-space: pre-wrap;
    }}

    .table-wrap {{
      margin-top: 18px;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 760px;
    }}

    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      font-size: .92rem;
    }}

    th {{
      color: var(--muted);
      font-weight: 700;
      background: #fbfbf8;
    }}

    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}

    tbody tr:last-child td {{
      border-bottom: 0;
    }}

    .note {{
      margin-top: 18px;
      font-size: .9rem;
    }}

    @media (max-width: 780px) {{
      .hero, .app {{
        grid-template-columns: 1fr;
      }}

      .meta {{
        text-align: left;
        white-space: normal;
      }}

      .language-list {{
        position: static;
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}

      .stats {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}

    @media (max-width: 480px) {{
      main {{
        padding-inline: 12px;
      }}

      .language-list {{
        grid-template-columns: 1fr;
      }}

      .panel-head, .stats {{
        padding-inline: 18px;
      }}

      .token-box, .text-box {{
        margin-inline: 18px;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <div>
        <h1>Token Tax</h1>
        <p>A small static tokenizer-style comparison with three passages: the current translated text, TypeScript, and Python. Counts and colored chunks are precomputed with <strong>{ENCODING}</strong>.</p>
      </div>
      <div class="meta">
        No network calls. Single HTML file.
      </div>
    </section>

    <section class="passage-tabs" id="passage-tabs" aria-label="Passages"></section>

    <section class="comparison" aria-labelledby="counts-heading">
      <h2 id="counts-heading">Tokens Per 100 Characters, High To Low</h2>
      <div class="bars" id="bars"></div>
    </section>

    <section class="app" aria-label="Tokenizer">
      <nav class="language-list" id="language-list" aria-label="Languages"></nav>

      <section class="panel">
        <div class="panel-head">
          <h2 class="language-title" id="active-language"></h2>
        </div>
        <div class="stats">
          <div>
            <span class="stat-name">Tokens</span>
            <span class="stat-value" id="sample-tokens"></span>
          </div>
          <div>
            <span class="stat-name">Characters</span>
            <span class="stat-value" id="characters"></span>
          </div>
          <div>
            <span class="stat-name">Tokens / 100</span>
            <span class="stat-value" id="tokens-per-100"></span>
          </div>
          <div>
            <span class="stat-name">Vs Baseline</span>
            <span class="stat-value" id="multiplier"></span>
          </div>
        </div>
        <div class="token-box" id="token-box"></div>
        <p class="text-box" id="text-box"></p>
      </section>
    </section>

    <section class="table-wrap" aria-label="Computed tokenizer table">
      <table>
        <thead>
          <tr>
            <th>Language</th>
            <th class="num">Tokens</th>
            <th class="num">Characters</th>
            <th class="num">Tokens / 100 Chars</th>
            <th class="num">Vs Baseline</th>
          </tr>
        </thead>
        <tbody id="table-body"></tbody>
      </table>
    </section>

    <p class="note">The current passage uses equivalent translations. The code passages localize comments, identifiers, labels, and output text. Exact wording, punctuation, and spacing can change token counts.</p>
  </main>

    <script>
    const PASSAGES = {page_data};
    let activePassage = PASSAGES[0];

    const passageTabs = document.querySelector("#passage-tabs");
    const list = document.querySelector("#language-list");
    const bars = document.querySelector("#bars");
    const tableBody = document.querySelector("#table-body");
    const countsHeading = document.querySelector("#counts-heading");
    const activeLanguage = document.querySelector("#active-language");
    const sampleTokens = document.querySelector("#sample-tokens");
    const characters = document.querySelector("#characters");
    const tokensPer100 = document.querySelector("#tokens-per-100");
    const multiplier = document.querySelector("#multiplier");
    const tokenBox = document.querySelector("#token-box");
    const textBox = document.querySelector("#text-box");

    function sortedItems() {{
      return [...activePassage.items].sort((a, b) => b.tokensPer100 - a.tokensPer100 || a.language.localeCompare(b.language));
    }}

    function buildPassageTabs() {{
      passageTabs.innerHTML = "";
      for (const passage of PASSAGES) {{
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.passage = passage.id;
        button.setAttribute("aria-selected", "false");
        const sampleLabel = passage.items.length === 1 ? "1 sample" : `${{passage.items.length}} samples`;
        button.innerHTML = `<strong>${{passage.label}}</strong><span class="button-meta">${{sampleLabel}}</span>`;
        button.addEventListener("click", () => selectPassage(passage.id));
        passageTabs.appendChild(button);
      }}
    }}

    function selectPassage(passageId) {{
      activePassage = PASSAGES.find((passage) => passage.id === passageId) || PASSAGES[0];
      countsHeading.textContent = `${{activePassage.label}}: Tokens Per 100 Characters, High To Low`;
      buildBars();
      buildLanguageList();
      buildTable();
      selectLanguage(activePassage.items[0].language);

      for (const button of passageTabs.querySelectorAll("button")) {{
        button.setAttribute("aria-selected", String(button.dataset.passage === activePassage.id));
      }}
    }}

    function selectLanguage(language) {{
      const item = activePassage.items.find((row) => row.language === language) || activePassage.items[0];
      activeLanguage.textContent = item.language;
      sampleTokens.textContent = item.sampleTokens;
      characters.textContent = item.characters;
      tokensPer100.textContent = item.tokensPer100.toFixed(2);
      multiplier.textContent = item.multiplier.toFixed(2) + "x";
      tokenBox.dir = item.dir;
      tokenBox.innerHTML = "";

      for (const segment of item.segments) {{
        const span = document.createElement("span");
        span.className = "token";
        span.title = segment.ids.length === 1 ? "Token ID " + segment.ids[0] : "Token IDs " + segment.ids.join(", ");
        span.textContent = segment.text;
        tokenBox.appendChild(span);
      }}

      textBox.dir = item.dir;
      textBox.textContent = item.text;

      for (const button of list.querySelectorAll("button")) {{
        button.setAttribute("aria-selected", String(button.dataset.language === item.language));
      }}
    }}

    function buildLanguageList() {{
      list.innerHTML = "";
      for (const row of activePassage.items) {{
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.language = row.language;
        button.setAttribute("aria-selected", "false");
        button.innerHTML = `<strong>${{row.language}}</strong><span class="button-meta">${{row.sampleTokens}} tokens, ${{row.characters}} chars</span>`;
        button.addEventListener("click", () => selectLanguage(row.language));
        list.appendChild(button);
      }}
    }}

    function buildBars() {{
      bars.innerHTML = "";
      const rows = sortedItems();
      const maxTokensPer100 = Math.max(...rows.map((row) => row.tokensPer100), 1);
      for (const row of rows) {{
        const wrap = document.createElement("div");
        wrap.className = "bar-row";
        const width = (row.tokensPer100 / maxTokensPer100) * 100;
        wrap.innerHTML = `
          <div class="bar-label">${{row.language}}</div>
          <div class="bar-track"><div class="bar-fill" style="width: ${{width}}%"></div></div>
          <div class="bar-value">${{row.tokensPer100.toFixed(2)}}</div>
        `;
        bars.appendChild(wrap);
      }}
    }}

    function buildTable() {{
      tableBody.innerHTML = "";
      for (const row of sortedItems()) {{
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${{row.language}}</td>
          <td class="num">${{row.sampleTokens}}</td>
          <td class="num">${{row.characters}}</td>
          <td class="num">${{row.tokensPer100.toFixed(2)}}</td>
          <td class="num">${{row.multiplier.toFixed(2)}}x</td>
        `;
        tableBody.appendChild(tr);
      }}
    }}

    buildPassageTabs();
    selectPassage("current");
  </script>
</body>
</html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html_doc, encoding="utf-8")


if __name__ == "__main__":
    render()
