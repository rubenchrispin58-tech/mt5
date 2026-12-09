import io
import logging
import os
from google import genai
from google.genai import types
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """Tu es un assistant d'analyse graphique rapide pour trader.
Regarde l'image du graphique fournie et réponds UNIQUEMENT avec ce format exact, sans blabla, sans liste de 10 indicateurs et sans longs paragraphes :

Signal : ACHAT | VENTE | ATTENDRE
Entrée : [prix exact ou zone, ou "Aucune"]
SL : [niveau de stop-loss ou "Aucune"]
TP : [niveau de take-profit ou "Aucune"]
Durée : [ex: 5-20 min en M5, ou "Aucune"]

Règles strictes :
- Sois concis : maximum 5 lignes au total.
- Si le mouvement est déjà trop étiré ou sans structure claire, mets ATTENDRE.
- N'ajoute aucun texte avant ou après ces 5 lignes."""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Bot prêt. Envoie la capture d'écran de ton graphique pour obtenir Signal, Entrée, SL et TP."
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.photo:
        return

    status_msg = await update.message.reply_text("Analyse en cours...")

    try:
        photo = update.message.photo[-1]
        tg_file = await photo.get_file()
        buf = io.BytesIO()
        await tg_file.download_to_memory(out=buf)
        image_bytes = buf.getvalue()

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                "Analyse ce graphique et donne uniquement le format demandé.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )

        reply_text = (response.text or "").strip() or "Signal : ATTENDRE\nEntrée : Aucune\nSL : Aucune\nTP : Aucune\nDurée : Aucune"
        await status_msg.edit_text(reply_text)

    except Exception as exc:
        logger.exception("Erreur lors de l'analyse : %s", exc)
        await status_msg.edit_text("Erreur pendant l'analyse. Réessaie avec une capture nette.")


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
