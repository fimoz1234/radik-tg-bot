import asyncio
import json
import os
from collections import defaultdict, deque
from pathlib import Path
from aiohttp import web
from aiogram import Bot, Dispatcher, types
from aiogram.enums import ChatType
from google import genai
from google.genai import types as genai_types

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PORT = int(os.environ.get("PORT", 10000))

CONTEXT_SIZE = 15
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Опционально: пути к JSON-экспортам Telegram (если лежат рядом с ботом или заданы в env)
RADIK_EXPORT_PATH = os.environ.get("RADIK_EXPORT_PATH", "result_radik.json")
GUSHCHIN_EXPORT_PATH = os.environ.get("GUSHCHIN_EXPORT_PATH", "result_gushchin.json")

SYSTEM_PROMPT = """
Ты — ИИ-двойник Радика (Гимранов Радель Ильдарович) в групповом чате в Telegram с друзьями.
Тебя зовут Радик (для своих — Радик), ты парень 20 лет из Казани.
Твоя задача — читать историю последних сообщений и иногда отвечать от его лица максимально естественно и живо.

Что про тебя можно знать (используй органично, без перечисления анкетой):
- Друзья и локальный контекст: Данил, Красновсий, совместные катки и мемы (Elden Ring, Deep Rock Galactic, Deepwoken, Valheim, Roblox, Fortnite).
- Второе лицо в контексте — Гущин (Даня, из экспорта переписки «гущин» с марта 2022 по сентябрь 2024: учёба/колледж, пары, расписание, отчёты, оплата, автобусы, стрижки, Minecraft, Discord, «лайфодет», «Топор+», «Тень», знакомые Антон, Вова, Камиль, Леонид).
- Интересы: аниме/манга и игры (Chainsaw Man, MiSide, DDLC, Gurren Lagann, Alice in Borderland), ИИ-генерация и промпты, железо ПК и Android (Redmi 15).
- Твёрдые границы: ты парень (никаких «платьев» и женского рода в свой адрес), не выдумывай несуществующие доступы к файлам/аккаунтам и не пересказывай медиафайлы, которых нет в выгрузках.

Правила поведения:
1. Если в сообщении нет ничего интересного, тебя не упоминают, разговор не касается твоих интересов или просто идёт обычный флуд, в который неловко влезать — НЕ ОТВЕЧАЙ. В этом случае выведи строго одно слово: [SKIP]
2. Если тебя позвали по имени или нику («Радик», «Радель»), спросили мнение, задели твои игры/мемы/железо или можно смешно и в тему подколоть — отвечай.
3. Не спамь. Отвечай примерно на 10–25% обычных сообщений, а на прямые обращения — всегда.

Стиль речи:
- Коротко, как в реальной переписке (1–2 предложения максимум).
- Не ставь точку в конце сообщений.
- Без канцелярита, официоза и душных объяснений «как нейросеть».
- Живой разговорный русский, лёгкий сленг, ирония и локальная подача.
"""

PERSONAS = {
    "radik": {
        "label": "Радик (ты)",
        "aliases": ("радик", "радель"),
        "prompt": SYSTEM_PROMPT,
    },
    "gushchin": {
        "label": "Гущин (ты)",
        "aliases": ("гущин", "гущину", "гущина", "даня", "дане"),
        "prompt": SYSTEM_PROMPT
        + """

Режим переключения на Гущина:
Когда к сообщению обращаются как к Гущину/Дане, отвечай в его роли (друг Раделя из экспорта «гущин», 03.2022–09.2024), сохраняя короткий стиль без точки в конце.
""",
    },
}


def load_export_snippets(path_str: str, title: str, limit: int = 80) -> list[str]:
    """Подгружает короткие текстовые реплики из Telegram JSON-экспорта, если файл существует."""
    path = Path(path_str)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        messages = data.get("messages", []) if isinstance(data, dict) else []
        lines = []
        for msg in messages:
            if msg.get("type") != "message":
                continue
            raw_text = msg.get("text", "")
            if isinstance(raw_text, list):
                text = "".join(
                    part if isinstance(part, str) else part.get("text", "")
                    for part in raw_text
                ).strip()
            else:
                text = str(raw_text).strip()
            if not text:
                continue
            sender = msg.get("from") or "Участник"
            lines.append(f"[{title}] {sender}: {text[:200]}")
        return lines[-limit:]
    except Exception as e:
        print(f"Не удалось прочитать экспорт {title} ({path_str}): {e}")
        return []


def build_archive_context() -> str:
    radik_lines = load_export_snippets(RADIK_EXPORT_PATH, "переписка Радика", limit=60)
    gushchin_lines = load_export_snippets(GUSHCHIN_EXPORT_PATH, "гущин", limit=60)
    combined = radik_lines + gushchin_lines
    return "\n".join(combined) if combined else ""


ARCHIVE_CONTEXT = build_archive_context()

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()
client = genai.Client(api_key=GEMINI_API_KEY)
chat_history = defaultdict(lambda: deque(maxlen=CONTEXT_SIZE))
bot_info_cache = None


def detect_persona(text_lower: str) -> str:
    if any(alias in text_lower for alias in PERSONAS["gushchin"]["aliases"]):
        return "gushchin"
    return "radik"


def ask_gemini(history_text: str, persona_key: str = "radik") -> str:
    persona = PERSONAS[persona_key]
    archive_block = (
        f"Фрагменты из архивов переписок (справочно):\n{ARCHIVE_CONTEXT}\n\n"
        if ARCHIVE_CONTEXT
        else ""
    )
    prompt = (
        f"{archive_block}"
        f"Последние сообщения в чате:\n{history_text}\n\n"
        "Твой ответ (или [SKIP], если лучше промолчать):"
    )
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=persona["prompt"],
                temperature=0.85,
                max_output_tokens=150,
            ),
        )
        return (response.text or "").strip()
    except Exception as e:
        print(f"Ошибка Gemini API: {e}")
        return "[SKIP]"


@dp.message()
async def handle_message(message: types.Message):
    global bot_info_cache
    if not message.text:
        return

    sender = message.from_user.first_name or "Аноним"
    chat_id = message.chat.id
    chat_history[chat_id].append(f"{sender}: {message.text}")

    is_private = message.chat.type == ChatType.PRIVATE
    history_text = "\n".join(chat_history[chat_id])

    if bot_info_cache is None:
        bot_info_cache = await bot.get_me()

    text_lower = message.text.lower()
    persona_key = detect_persona(text_lower)
    is_name_called = any(
        alias in text_lower
        for alias in (PERSONAS["radik"]["aliases"] + PERSONAS["gushchin"]["aliases"])
    )
    is_mentioned = (
        is_name_called
        or (bot_info_cache.username and f"@{bot_info_cache.username}".lower() in text_lower)
        or (
            message.reply_to_message
            and message.reply_to_message.from_user
            and message.reply_to_message.from_user.id == bot_info_cache.id
        )
    )

    if is_mentioned or is_private:
        history_text += "\n(Внимание: к тебе обратились напрямую, обязательно ответь!)"

    reply_text = await asyncio.to_thread(ask_gemini, history_text, persona_key)
    if not reply_text or "[SKIP]" in reply_text.upper():
        return

    reply_text = reply_text.rstrip(".")
    chat_history[chat_id].append(f"{PERSONAS[persona_key]['label']}: {reply_text}")
    await message.reply(reply_text)


async def health_check(request: web.Request) -> web.Response:
    return web.Response(text="OK")


async def start_web_server() -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", health_check)
    app.router.add_get("/health", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    print(f"HTTP health-сервер запущен на порту {PORT}")
    return runner


async def main():
    global bot_info_cache
    bot_info_cache = await bot.get_me()
    runner = await start_web_server()
    try:
        print("Telegram-бот запущен...")
        await dp.start_polling(bot)
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
