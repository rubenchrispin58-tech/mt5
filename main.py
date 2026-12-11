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
from telegram.error import Conflict, NetworkError, TimedOut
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
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram.ext.Updater").setLevel(logging.WARNING)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PORT = int(os.environ.get("PORT", "10000"))

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise SystemExit("Variables manquantes : TELEGRAM_TOKEN et/ou GEMINI_API_KEY")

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
    http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000),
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


class AnalysisError(Exception):
    """Erreur prête à être affichée à l'utilisateur."""


async def call_gemini(image_bytes: bytes, mime_type: str) -> str:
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
                    model,
                    attempt,
                    code,
                    getattr(exc, "message", exc),
                )
                if code == 404:
                    break
                if code in (400, 401, 403):
                    raise AnalysisError(
                        f"Erreur API Gemini ({code}). Vérifie GEMINI_API_KEY."
                    ) from exc
                if code in (429, 500, 502, 503, 504):
                    if attempt < MAX_ATTEMPTS_PER_MODEL:
                        await asyncio.sleep(2**attempt)
                        continue
                    break
                raise AnalysisError(f"Erreur API Gemini ({code}).") from exc

            except asyncio.TimeoutError:
                logger.warning("Timeout Gemini modèle=%s tentative=%d", model, attempt)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    continue
                break

    if last_code == 429:
        raise AnalysisError("Quota Gemini atteint. Réessaie dans une minute.")
    if last_code == 404:
        raise AnalysisError("Aucun modèle Gemini valide trouvé. Vérifie GEMINI_MODEL.")
    raise AnalysisError("Gemini ne répond pas pour le moment. Réessaie dans un instant.")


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
    r"^[\W_]*(signal|entrée|entree|sl|tp|durée|duree)[\W_]*:\s*(.+)$",
    re.IGNORECASE,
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
        f"{k} : {values.get(k) or 'Aucune'}"
        for k in ("Signal", "Entrée", "SL", "TP", "Durée")
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            "Bot prêt et actif. Envoie la capture de ton graphique pour obtenir Signal, Entrée, SL et TP."
        )


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg:
        return

    if msg.photo:
        tg_file_obj = msg.photo[-1]
        mime_type = "image/jpeg"
    elif msg.document and (msg.document.mime_type or "").startswith("image/"):
        tg_file_obj = msg.document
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
        await status_msg.edit_text(
            "Erreur pendant l'analyse. Réessaie avec une capture nette."
        )


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    err = context.error
    if isinstance(err, Conflict):
        logger.warning(
            "Conflit Telegram détecté (autre instance active avec le même token). Nouvelle tentative prévue."
        )
        return
    logger.error("Erreur Telegram non gérée", exc_info=err)


async def health_check(request: web.Request) -> web.Response:
    return web.Response(status=200, text="OK")


async def start_http_server(port: int) -> web.AppRunner:
    web_app = web.Application()
    web_app.router.add_get("/", health_check)
    web_app.router.add_get("/health", health_check)
    runner = web.AppRunner(web_app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", port).start()
    logger.info("Serveur HTTP prêt pour UptimeRobot sur le port %s", port)
    return runner


async def run_telegram_loop(stop_event: asyncio.Event) -> None:
    """Fait tourner le bot en boucle et le relance automatiquement en cas de coupure."""
    backoff = 3

    while not stop_event.is_set():
        ptb_app = (
            ApplicationBuilder()
            .token(TELEGRAM_TOKEN)
            .concurrent_updates(True)
            .build()
        )
        ptb_app.add_handler(CommandHandler("start", start))
        ptb_app.add_handler(
            MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image)
        )
        ptb_app.add_error_handler(on_error)

        polling_started = False
        try:
            await ptb_app.initialize()
            await ptb_app.start()
            await ptb_app.updater.start_polling(
                drop_pending_updates=True,
                allowed_updates=Update.ALL_TYPES,
            )
            polling_started = True
            backoff = 3
            logger.info("Bot Telegram connecté en boucle")

            while not stop_event.is_set():
                if not ptb_app.updater.running:
                    raise RuntimeError("Le polling Telegram s'est arrêté de manière inattendue.")
                await asyncio.sleep(5)

        except Conflict:
            logger.warning(
                "Conflit getUpdates : une autre instance tourne peut-être encore. Attente %ss...",
                backoff,
            )
        except (NetworkError, TimedOut) as exc:
            logger.warning("Coupure réseau Telegram (%s). Reconnexion dans %ss...", exc, backoff)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Erreur dans la boucle Telegram (%s). Relance dans %ss...", exc, backoff)

        finally:
            try:
                if polling_started and ptb_app.updater.running:
                    await ptb_app.updater.stop()
            except Exception:
                pass
            try:
                if ptb_app.running:
                    await ptb_app.stop()
            except Exception:
                pass
            try:
                await ptb_app.shutdown()
            except Exception:
                pass

        if not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                backoff = min(backoff * 2, 30)


async def run_all() -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    runner = await start_http_server(PORT)
    logger.info("Modèles Gemini actifs : %s", MODELS)

    try:
        await run_telegram_loop(stop_event)
    finally:
        logger.info("Fermeture propre du service...")
        await runner.cleanup()


def main() -> None:
    while True:
        try:
            asyncio.run(run_all())
            break
        except KeyboardInterrupt:
            break
        except Exception:
            logger.exception("Crash global inattendu, relance du processus dans 5s...")
            import time

            time.sleep(5)


if __name__ == "__main__":
    main()
