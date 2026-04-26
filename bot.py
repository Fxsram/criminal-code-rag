from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from config import TELEGRAM_BOT_TOKEN
from rag import ask_question, load_chunks_from_chroma


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Я юридический бот. Задай вопрос по загруженным документам."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text

    await update.message.reply_text("Ищу ответ...")

    try:
        answer = ask_question(question)
        await update.message.reply_text(answer)
    except Exception as e:
        print("BOT ERROR:", e)
        await update.message.reply_text("Произошла ошибка при обработке вопроса.")


def main():
    load_chunks_from_chroma()

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Telegram bot started")
    app.run_polling()


if __name__ == "__main__":
    main()