"""Сборка презентации: uv run --with python-pptx python docs/presentation/build.py"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
GREEN, DARK, MINT, BG, MUTED, WHITE, AMBER = (
    RGBColor.from_string(c) for c in ("0F6B5C", "1C2A28", "DCEFE9", "F5F7F6", "5F6F6C", "FFFFFF", "B7791F")
)
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def box(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = fill
    b.line.fill.background()
    b.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.06
    return b


def text(s, x, y, w, h, content, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = t.text_frame
    f.word_wrap = True
    f.vertical_anchor = anchor
    f.margin_left = f.margin_right = Inches(0.05)
    for i, line in enumerate(content if isinstance(content, list) else [content]):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph()
        p.alignment = align
        p.space_after = Pt(size * 0.45)
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = color
    return t


def slide(title, kicker=""):
    s = prs.slides.add_slide(BLANK)
    box(s, 0, 0, 13.333, 7.5, BG, MSO_SHAPE.RECTANGLE)
    box(s, 0, 0, 0.18, 7.5, GREEN, MSO_SHAPE.RECTANGLE)
    if kicker:
        text(s, 0.6, 0.35, 12, 0.4, kicker.upper(), 12, GREEN, True)
    text(s, 0.6, 0.65, 12.2, 0.8, title, 30, DARK, True)
    text(s, 12.2, 7.0, 0.8, 0.3, str(len(prs.slides)), 11, MUTED, align=PP_ALIGN.RIGHT)
    return s


def card(s, x, y, w, h, title, body, fill=WHITE, size=15):
    box(s, x, y, w, h, fill)
    text(s, x + 0.2, y + 0.18, w - 0.4, 0.5, title, 18, GREEN, True)
    text(s, x + 0.2, y + 0.75, w - 0.4, h - 0.9, body, size)


def bullets(items):
    return [f"•  {i}" for i in items]


def grid(s, cards, cols=3, top=1.7, height=2.4, size=15):
    gap = 0.25
    w = (12.1 - gap * (cols - 1)) / cols
    for i, (t, b) in enumerate(cards):
        r, c = divmod(i, cols)
        card(s, 0.6 + c * (w + gap), top + r * (height + gap), w, height, t, b, size=size)


# 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, GREEN, MSO_SHAPE.RECTANGLE)
text(s, 0.9, 2.0, 11.5, 0.5, "TRAVEL AGENT", 16, MINT, True)
text(s, 0.9, 2.5, 11.5, 1.8, "Мультиагентный планировщик путешествий", 46, WHITE, True)
text(s, 0.9, 4.5, 11, 1.0, "Подбор билетов, отелей и туров для всей группы с учётом бюджета и предпочтений", 22, MINT)
text(s, 0.9, 6.3, 11, 0.5, "LangGraph · GigaChat · MCP · FastAPI · SQLAlchemy", 16, MINT)

# 2
s = slide("Задача", "Идея")
box(s, 0.6, 1.7, 12.1, 1.5, MINT)
text(s, 0.9, 1.85, 11.5, 1.2, "«Нас трое, ребёнку 7 лет. Хотим в Сочи на неделю за 200 тысяч. "
     "Жена не переносит ночные рейсы. А если поехать на пару дней позже?»", 21, DARK, anchor=MSO_ANCHOR.MIDDLE)
grid(s, [
    ("Понять группу", "Состав, возраст, ограничения и предпочтения каждого участника"),
    ("Подобрать план", "Билеты и отель или пакетный тур в рамках бюджета"),
    ("Менять без потерь", "Пересчёт при новых условиях, разница «было → стало» и откат"),
], top=3.6, height=2.4, size=17)

# 3
s = slide("Архитектура", "Устройство")
nodes = [(0.6, 3.0, "Браузер", "Чат и карточка плана"), (3.75, 3.0, "ml_service", "LangGraph\nGigaChat"),
         (7.0, 1.8, "core_service", "Оптимизатор\nБизнес-правила"), (7.0, 4.3, "research_service", "Только чтение\nсправочных данных"),
         (10.3, 1.8, "Данные", "БД, Tourvisor,\nAviasales"), (10.3, 4.3, "Источники", "Open-Meteo, Викигид,\nЦБ РФ, 2ГИС, Яндекс")]
for x, y, t, b in nodes:
    box(s, x, y, 2.5, 1.7, WHITE if x != 3.75 else MINT)
    text(s, x + 0.1, y + 0.2, 2.3, 0.4, t, 17, GREEN, True, PP_ALIGN.CENTER)
    text(s, x + 0.1, y + 0.7, 2.3, 0.9, b.split("\n"), 14, DARK, align=PP_ALIGN.CENTER)
for x, y, label in ((3.08, 3.7, "HTTP"), (6.28, 2.5, "MCP"), (6.28, 5.0, "MCP"), (9.55, 2.5, ""), (9.55, 5.0, "")):
    text(s, x - 0.1, y - 0.35, 0.9, 0.3, label, 10, MUTED, True, PP_ALIGN.CENTER)
    text(s, x - 0.1, y - 0.05, 0.9, 0.4, "→", 22, GREEN, True, PP_ALIGN.CENTER)
text(s, 0.6, 6.4, 12, 0.5, "Главный принцип: модель понимает человека, а считает и решает детерминированный код.", 17, GREEN, True)

# 4
s = slide("Как проходит один ход диалога", "Агентный граф")
steps = [("Гард", "Защита от\nprompt injection"), ("Контекст", "Группа и\nтекущий план"), ("Классификатор", "Интенты\nсообщения"),
         ("Группа", "Обновление\nпрофилей"), ("Субагенты", "Билеты, отели,\nтуры, план, совет"), ("Проверка", "Сверка с\nпредпочтениями"),
         ("Ответ", "Агрегатор и\nвалидатор")]
for i, (t, b) in enumerate(steps):
    x = 0.6 + i * 1.75
    box(s, x, 2.0, 1.6, 1.8, MINT if i in (2, 4) else WHITE)
    text(s, x, 2.15, 1.6, 0.4, t, 12, GREEN, True, PP_ALIGN.CENTER)
    text(s, x + 0.05, 2.7, 1.5, 1.0, b.split("\n"), 12, DARK, align=PP_ALIGN.CENTER)
grid(s, [
    ("Ограниченные права", "Каждый субагент видит только инструменты своего домена и операции"),
    ("Факты из бэкенда", "Цены, рейсы и отели берутся из ответов core_service"),
    ("Валидатор без модели", "Ловит выдуманные суммы и даты, ложные «сохранил» и «забронировал»"),
], top=4.3, height=2.2, size=16)

# 5
s = slide("Оптимизатор поездки", "core_service")
card(s, 0.6, 1.7, 5.9, 4.9, "Как выбирается вариант", bullets([
    "Перебор связок «туда + обратно + отель» и пакетных туров",
    "Цена считается на всю группу с учётом возраста детей",
    "Оценка: дешевизна и качество с весом от приоритета",
    "Бонус за сохранение уже выбранных позиций",
    "Желательные удобства дают бонус и не отсекают варианты",
]), size=16)
card(s, 6.8, 1.7, 5.9, 4.9, "Как план меняется", bullets([
    "Хранятся условия, план выводится из них",
    "Позиции можно закрепить: «отель оставь»",
    "Конфликт закрепления и нового требования отклоняется",
    "При отказе называется минимум цены и что ослабить",
    "Каждая версия сохраняется, доступен откат",
]), size=16)

# 6
s = slide("Что добавлено по плану развития", "Новая версия")
grid(s, [
    ("Предпросмотр", "«А если…» показывает варианты, не меняя сохранённый план"),
    ("Быстрый путь", "Кнопки и простые команды выполняются без вызова модели"),
    ("Надёжность", "Авторизация по токену, идемпотентность, проверка ревизий, миграции"),
    ("Поставщик туров", "Адаптер Tourvisor с перепроверкой цены и условий"),
    ("Справочный MCP", "Отдельный сервер только для чтения внешних источников"),
    ("Оценка качества", "46 контрольных диалогов для прогона на реальном GigaChat"),
], height=2.35, size=16)

# 7
s = slide("Предпросмотр изменений", "Интерфейс")
s.shapes.add_picture(str(HERE / "preview.png"), Inches(0.6), Inches(1.6), height=Inches(5.3))
text(s, 9.4, 1.8, 3.4, 5.0, bullets([
    "До трёх вариантов с разницей в цене",
    "План меняется только после явного выбора",
    "Если поездка или цена изменились, вариант не применяется",
    "Экспорт плана в календарь",
]), 16)

# 8
s = slide("Туры поставщика", "Реальные данные")
flow = [("Поиск", "offer_search"), ("Проверка условий", "да / нет / не проверено"), ("Перепроверка", "offer_recheck"),
        ("Переход", "ссылка продавца")]
for i, (t, b) in enumerate(flow):
    x = 0.6 + i * 3.1
    box(s, x, 1.8, 2.8, 1.4, MINT)
    text(s, x + 0.1, 2.0, 2.6, 0.4, t, 18, GREEN, True, PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.55, 2.6, 0.4, b, 14, DARK, align=PP_ALIGN.CENTER)
    if i < 3:
        text(s, x + 2.75, 2.25, 0.4, 0.4, "›", 24, GREEN, True, PP_ALIGN.CENTER)
grid(s, [
    ("Честный статус", "Неизвестное время рейса или багаж помечаются как «не проверено»"),
    ("Полная цена", "Обязательные доплаты входят в итог, изменения цены показываются явно"),
    ("Демо-режим", "Без токена Tourvisor работает синтетический поставщик с тем же контрактом"),
], top=3.7, height=2.6, size=16)

# 9
s = slide("Внешние источники", "Интеграции")
rows = [("Источник", "Назначение", "Доступ"), ("Tourvisor", "Пакетные туры и перепроверка", "Токен турагента"),
        ("Aviasales Data API", "Ориентировочные цены авиабилетов", "Токен Travelpayouts"),
        ("Open-Meteo", "Прогноз и погода прошлых лет", "Открытый"), ("Викигид", "Сведения о городе", "Открытый"),
        ("Банк России", "Курсы валют", "Открытый"), ("2ГИС", "Поиск мест", "API-ключ"),
        ("Yandex Search API", "Веб-поиск для советчика", "API-ключ")]
table = s.shapes.add_table(len(rows), 3, Inches(0.6), Inches(1.7), Inches(12.1), Inches(4.8)).table
for c, w in enumerate((3.4, 5.5, 3.2)):
    table.columns[c].width = Inches(w)
for r, row in enumerate(rows):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = GREEN if r == 0 else WHITE if r % 2 else MINT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run()
        run.text = value
        run.font.size, run.font.name, run.font.bold = Pt(16), FONT, r == 0
        run.font.color.rgb = WHITE if r == 0 else DARK

# 10
s = slide("Надёжность и безопасность", "Инженерия")
grid(s, [
    ("Доступ", "Подписанный токен пользователя и подпись MCP-подключения между сервисами"),
    ("Идемпотентность", "Повтор запроса после сбоя не создаёт вторую поездку"),
    ("Ревизии", "Правка устаревшей версии плана отклоняется"),
    ("Миграции", "Версионное обновление схемы БД при запуске"),
    ("Изоляция источников", "Справочный сервер не имеет доступа к БД поездок"),
    ("Логи", "Подписи и ключи из адресов скрываются"),
], height=2.35, size=16)

# 11
s = slide("Проверка качества", "Тестирование")
for i, (n, label) in enumerate((("44/46", "GigaChat-2-Max, медиана 15 с"), ("44/46", "ГигаЧат 4, медиана 33 с"), ("46", "контрольных диалогов"))):
    x = 0.6 + i * 4.1
    box(s, x, 1.8, 3.9, 1.9, WHITE)
    text(s, x, 1.95, 3.9, 0.9, n, 44, GREEN, True, PP_ALIGN.CENTER)
    text(s, x + 0.2, 2.95, 3.5, 0.6, label, 16, DARK, align=PP_ALIGN.CENTER)
text(s, 0.6, 4.2, 12, 2.5, bullets([
    "Обе модели прошли 44 диалога. У второй не прошли спа и конфликт отеля",
    "У ГигаЧата 4 спа прошёл, не прошли «Миша не едет» из-за таймаута и тот же конфликт отеля",
    "Проверка смотрит на интент, инструмент и состояние поездки, а не на красоту фразы",
]), 18)

# 12
s = slide("Где ответ лучше и где слабее", "Сравнение")
card(s, 0.6, 1.7, 5.9, 4.9, "ГигаЧат 4 ровнее", bullets([
    "«Верни как было»: вернул прежние 132 772 ₽",
    "«Бюджет 200 тысяч»: план уже укладывается, его не трогает",
    "«Без Миши»: план на двоих без ложного «ничего не изменилось»",
    "«Без ночных рейсов»: в ответе есть рейсы, время и сумма",
]), size=16)
card(s, 6.8, 1.7, 5.9, 4.9, "Где ответ слабый", bullets([
    "GigaChat-2-Max на откате оставил 43 245 ₽",
    "GigaChat-2-Max на спа записал бассейн",
    "Обе модели переписали отель вопреки «оставь»",
    "ГигаЧат 4 не обновил состав после таймаута",
]), fill=MINT, size=16)

NOTES = [
    "Продукт. Планировщик поездки для группы: человек пишет обычной фразой, система собирает план и даёт его менять.",
    "Продукт. Запрос группы сразу требует понять состав, подобрать вариант в бюджете и пересчитать план при новых условиях.",
    "Инженер. Три сервиса: диалог, ядро с оптимизатором и справочный сервис только на чтение. Модель понимает человека, считает код.",
    "Инженер. Ход идёт по графу: защита, контекст, намерения, узкие исполнители, ответ из фактов и проверка без модели.",
    "Инженер. План выбирает код: перебор, цена на группу, закрепление позиций, отказ с минимумом цены и откат версии.",
    "Продукт. Предпросмотр, быстрые команды, туры поставщика, справочный сервис и 46 контрольных диалогов.",
    "Продукт. «А если» показывает до трёх вариантов. План меняется только после выбора и только если цена не устарела.",
    "Инженер. Тур: поиск, проверка условий, перепроверка, ссылка. Неизвестное помечается как «не проверено».",
    "Инженер. Aviasales — ориентир цены, 2ГИС — места, поиск Яндекса — советчик. Tourvisor и каталог поездки ещё не боевые.",
    "Инженер. Токен, идемпотентность, ревизии, миграции, изоляция справочного сервиса и скрытие ключей в логах.",
    "Продукт. Обе модели прошли 44 из 46. Инженер. GigaChat-2-Max быстрее, медиана 15 секунд против 33 у ГигаЧата 4.",
    "Инженер. ГигаЧат 4 ровнее на откате, бюджете и составе. Продукт. Обе модели срываются на конфликте закреплённого отеля.",
]
# 13
s = slide("Один запрос в логах и Langfuse", "Трейс")
text(s, 0.6, 1.55, 12.1, 0.7, "Запрос: туры в Сочи из Москвы, вылет 20 января 2027, 7 ночей. Ход занял 12,4 с.", 16, DARK)
card(s, 0.6, 2.3, 6.0, 4.3, "Лог сервиса", bullets([
    "classifier: tour_search",
    "tours вызвал offer_search, ok",
    "pipeline_completed за 12402 мс",
]), size=15)
card(s, 6.85, 2.3, 5.85, 4.3, "Трейс Langfuse", bullets([
    "context_fetch: trip_get и traveler_list",
    "classifier → GigaChat-2-Max",
    "tours → offer_search → ответ модели",
    "aggregator → validator",
]), fill=MINT, size=15)

NOTES.append("Инженер. Один запрос виден в логе и в Langfuse: классификатор, offer_search, вызовы GigaChat-2-Max, сборка ответа и проверка.")

for slide_, note in zip(prs.slides, NOTES, strict=True):
    slide_.notes_slide.notes_text_frame.text = note

prs.save(HERE / "travel_agent.pptx")
