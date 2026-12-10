import asyncio
import io
import logging
import os
import re
import signal

from aiohttp import web
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("trading-bot")
# Évite de logger les URL complètes (elles contiennent le token Telegram)
logging.getLogger("httpx").setLevel(logging.WARNING)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
PORT = int(os.environ.get("PORT", "10000"))

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise SystemExit("Variables manquantes : TELEGRAM_TOKEN et/ou GEMINI_API_KEY")

# Modèle principal + modèles de secours (utilisés si 404 / quota / surcharge).
# Surchargeable sans toucher au code via GEMINI_MODEL et GEMINI_FALLBACK_MODELS
# (liste séparée par des virgules) dans les variables d'environnement Render.
PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
FALLBACK_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-2.5-flash-lite"
    ).split(",")
    if m.strip()
]
MODELS = [PRIMARY_MODEL] + [m for m in FALLBACK_MODELS if m != PRIMARY_MODEL]

REQUEST_TIMEOUT_S = 60
MAX_ATTEMPTS_PER_MODEL = 3

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000),  # en ms
)

SYSTEM_PROMPT = """Tu es un assistant d'analyse graphique rapide pour trader.
Regarde l'image du graphique fournie et réponds UNIQUEMENT avec ce format exact, sans blabla, sans liste de 10 indicateurs et sans longs paragraphes :

Signal : ACHAT | VENTE | ATTENDRE
Entrée : [prix exact ou zone, ou "Aucune"]
SL : [niveau de stop-loss ou "Aucune"]
TP : [niveau de take-profit ou "Aucune"]
Durée : [ex: 5-20 min en M5, ou "Aucune"]

Règles strictes :
- Sois concis : maximum 5 lignes au total.
- Pour "Signal", choisis UNE seule valeur : ACHAT, VENTE ou ATTENDRE.
- Si le mouvement est déjà trop étiré ou sans structure claire, mets ATTENDRE.
- N'utilise que des niveaux de prix lisibles sur l'image ; n'invente rien.
- N'ajoute aucun texte avant ou après ces 5 lignes."""

FALLBACK_REPLY = (
    "Signal : ATTENDRE\nEntrée : Aucune\nSL : Aucune\nTP : Aucune\nDurée : Aucune"
)


# --------------------------------------------------------------------------
# Appel Gemini avec gestion d'erreurs
# --------------------------------------------------------------------------
class AnalysisError(Exception):
    """Erreur avec un message déjà prêt à être affiché à l'utilisateur."""


async def call_gemini(image_bytes: bytes, mime_type: str) -> str:
    """Appelle Gemini (async). Gère 404 / 429 / 5xx avec retry + modèles de secours."""
    last_code = None

    for model in MODELS:
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model,
                        contents=[
                            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                            "Analyse ce graphique et donne uniquement le format demandé.",
                        ],
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=0.2,
                        ),
                    ),
                    timeout=REQUEST_TIMEOUT_S + 5,
                )
                return (response.text or "").strip()

            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                last_code = code
                logger.warning(
                    "Gemini APIError modèle=%s tentative=%d code=%s msg=%s",
                    model, attempt, code, getattr(exc, "message", exc),
                )

                if code == 404:
                    # Modèle inconnu / retiré -> on passe directement au suivant
                    break
                if code in (400, 401, 403):
                    # Clé invalide, API non activée, requête invalide : inutile de réessayer
                    raise AnalysisError(
                        f"Erreur API Gemini ({code}). Vérifie GEMINI_API_KEY et l'accès au modèle."
                    ) from exc
                if code in (429, 500, 502, 503, 504):
                    if attempt < MAX_ATTEMPTS_PER_MODEL:
                        await asyncio.sleep(2 ** attempt)  # 2s, 4s
                        continue
                    break  # on tente le modèle suivant (quota séparé souvent)
                raise AnalysisError(f"Erreur API Gemini inattendue ({code}).") from exc

            except asyncio.TimeoutError:
                logger.warning("Timeout Gemini modèle=%s tentative=%d", model, attempt)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    continue
                break

    if last_code == 429:
        raise AnalysisError("Quota Gemini atteint pour le moment. Réessaie dans une minute.")
    if last_code == 404:
        raise AnalysisError(
            "Aucun modèle Gemini valide trouvé. Vérifie la variable GEMINI_MODEL sur Render."
        )
    raise AnalysisError("Gemini ne répond pas pour le moment. Réessaie dans un instant.")


# --------------------------------------------------------------------------
# Mise en forme stricte de la réponse (5 lignes)
# --------------------------------------------------------------------------
_KEY_MAP = {
    "signal": "Signal",
    "entrée": "Entrée",
    "entree": "Entrée",
    "sl": "SL",
    "tp": "TP",
    "durée": "Durée",
    "duree": "Durée",
}
_LINE_RE = re.compile(
    r"^[\W_]*(signal|entrée|entree|sl|tp|durée|duree)[\W_]*:\s*(.+)$", re.IGNORECASE
)


def format_reply(raw: str) -> str:
    values = {}
    for line in raw.splitlines():
        m = _LINE_RE.match(line.strip())
        if m:
            key = _KEY_MAP[m.group(1).lower()]
            values.setdefault(key, m.group(2).strip(" *`_"))

    if "Signal" not in values:
        return FALLBACK_REPLY

    sig = values["Signal"].upper()
    found = [s for s in ("ACHAT", "VENTE", "ATTENDRE") if s in sig]
    values["Signal"] = found[0] if len(found) == 1 else "ATTENDRE"

    return "\n".join(
        f"{k} : {values.get(k) or 'Aucune'}" for k in ("Signal", "Entrée", "SL", "TP", "Durée")
    )


# --------------------------------------------------------------------------
# Handlers Telegram
# --------------------------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Bot prêt. Envoie la capture d'écran de ton graphique pour obtenir Signal, Entrée, SL et TP."
    )


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg:
        return

    if msg.photo:
        tg_file_obj = msg.photo[-1]  # meilleure résolution
        mime_type = "image/jpeg"
    elif msg.document and (msg.document.mime_type or "").startswith("image/"):
        tg_file_obj = msg.document  # image envoyée « en fichier »
        mime_type = msg.document.mime_type
    else:
        return

    status_msg = await msg.reply_text("Analyse en cours...")

    try:
        tg_file = await tg_file_obj.get_file()
        buf = io.BytesIO()
        await tg_file.download_to_memory(out=buf)
        raw = await call_gemini(buf.getvalue(), mime_type)
        await status_msg.edit_text(format_reply(raw))

    except AnalysisError as exc:
        await status_msg.edit_text(str(exc))
    except Exception:
        logger.exception("Erreur inattendue pendant l'analyse")
        await status_msg.edit_text("Erreur pendant l'analyse. Réessaie avec une capture nette.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Capte aussi l'erreur « Conflict » si deux instances font du polling en même temps
    logger.error("Erreur Telegram non gérée", exc_info=context.error)


# --------------------------------------------------------------------------
# Serveur HTTP (pour Render Web Service) + polling Telegram
# --------------------------------------------------------------------------
async def health_check(request: web.Request) -> web.Response:
    return web.Response(text="OK")


async def run_all() -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # Windows
            pass

    # 1) Serveur HTTP en premier : Render doit voir le port ouvert rapidement
    web_app = web.Application()
    web_app.router.add_get("/", health_check)
    web_app.router.add_get("/health", health_check)
    runner = web.AppRunner(web_app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    logger.info("Serveur HTTP démarré sur le port %s", PORT)
    logger.info("Modèles Gemini (ordre d'essai) : %s", MODELS)

    # 2) Bot Telegram en polling
    ptb_app = ApplicationBuilder().token(TELEGRAM_TOKEN).concurrent_updates(True).build()
    ptb_app.add_handler(CommandHandler("start", start))
    ptb_app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image))
    ptb_app.add_error_handler(on_error)

    await ptb_app.initialize()
    await ptb_app.start()
    await ptb_app.updater.start_polling(drop_pending_updates=True)
    logger.info("Bot Telegram démarré (polling)")

    try:
        await stop_event.wait()
    finally:
        logger.info("Arrêt en cours...")
        await ptb_app.updater.stop()
        await ptb_app.stop()
        await ptb_app.shutdown()
        await runner.cleanup()


def main() -> None:
    asyncio.run(run_all())


if __name__ == "__main__":
    main()
