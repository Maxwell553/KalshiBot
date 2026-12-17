"""24/7 Production Operations: NTP/Chrony Clock Sync, Encrypted DB Backups,
Multi-Channel Webhook Alerting (Slack/Discord/Telegram/Email), and Status Dashboard.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json
import logging
import os
import smtplib
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
from cryptography.fernet import Fernet

from kalshi_weather.settlement_auditor import get_quarantined_stations
from kalshi_weather.storage import WeatherStorage, utc_now_iso

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# 1. Strict Clock Sync Verification (Kalshi ±30s Auth Timestamp Window)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ClockSyncStatus:
    source: str
    offset_seconds: float | None
    healthy: bool
    warning: bool
    detail: str


def check_clock_sync(
    *,
    warn_threshold_seconds: float = 2.0,
    max_allowed_seconds: float = 10.0,
    http_reference_url: str = "https://external-api.kalshi.com/trade-api/v2/exchange/status",
    allow_http_fallback: bool = True,
) -> ClockSyncStatus:
    """Verify host clock drift stays well inside Kalshi's ±30s authenticated request window.

    Checks `chronyc tracking` first (standard on Linux VPS), then falls back to comparing
    local UTC time against Kalshi's HTTPS `Date` header when requested.
    """
    try:
        out = subprocess.check_output(
            ["chronyc", "tracking"],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).decode("utf-8", errors="replace")
        for line in out.splitlines():
            if line.lower().startswith("system time"):
                # e.g. "System time     : 0.000123456 seconds fast of NTP time"
                parts = line.split(":", 1)[1].strip().split()
                offset = float(parts[0])
                if "slow" in line.lower():
                    offset = -offset
                abs_off = abs(offset)
                return ClockSyncStatus(
                    source="chronyc",
                    offset_seconds=round(offset, 6),
                    healthy=abs_off <= max_allowed_seconds,
                    warning=abs_off > warn_threshold_seconds,
                    detail=f"chrony offset={offset:+.4f}s (max +/-{max_allowed_seconds:.1f}s)",
                )
    except Exception:
        pass

    if allow_http_fallback:
        try:
            t0 = datetime.now(timezone.utc)
            resp = httpx.head(http_reference_url, timeout=5.0)
            t1 = datetime.now(timezone.utc)
            date_hdr = resp.headers.get("Date")
            if date_hdr:
                srv_dt = parsedate_to_datetime(date_hdr).astimezone(timezone.utc)
                local_mid = t0 + (t1 - t0) / 2
                offset = (local_mid - srv_dt).total_seconds()
                abs_off = abs(offset)
                return ClockSyncStatus(
                    source="https_date",
                    offset_seconds=round(offset, 3),
                    healthy=abs_off <= max_allowed_seconds,
                    warning=abs_off > warn_threshold_seconds,
                    detail=f"HTTPS Date offset={offset:+.2f}s (max +/-{max_allowed_seconds:.1f}s)",
                )
        except Exception as exc:
            return ClockSyncStatus(
                source="unavailable",
                offset_seconds=None,
                healthy=False,
                warning=True,
                detail=f"Clock sync verification failed: {exc}",
            )

    return ClockSyncStatus(
        source="unavailable",
        offset_seconds=None,
        healthy=False,
        warning=True,
        detail="Neither chronyc nor HTTP clock reference available",
    )


# ----------------------------------------------------------------------
# 2. Online Consistent Encrypted SQLite Backups (Fernet AES-128-CBC + HMAC)
# ----------------------------------------------------------------------
def _derive_fernet_key(passphrase: str) -> bytes:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        b"kalshi-weather-backup-salt-v1",
        200_000,
        dklen=32,
    )
    return base64.urlsafe_b64encode(dk)


def create_encrypted_backup(
    *,
    db_path: Path | str,
    backup_dir: Path | str,
    passphrase: str,
) -> dict[str, Any]:
    """Create a WAL-safe online SQLite snapshot, gzip-compress it, and encrypt with Fernet."""
    if not passphrase or len(passphrase) < 8:
        raise ValueError("Backup encryption passphrase must be at least 8 characters.")
    src_path = Path(db_path)
    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmp_sqlite = out_dir / f".tmp_{src_path.stem}_{ts_tag}.sqlite"
    enc_path = out_dir / f"{src_path.stem}_{ts_tag}.sqlite.gz.enc"

    src_conn = sqlite3.connect(str(src_path))
    dst_conn = sqlite3.connect(str(tmp_sqlite))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    try:
        raw_bytes = tmp_sqlite.read_bytes()
        gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
        token = Fernet(_derive_fernet_key(passphrase)).encrypt(gz_bytes)
        enc_path.write_bytes(token)
        sha = hashlib.sha256(token).hexdigest()
        return {
            "source_db": str(src_path),
            "backup_file": str(enc_path),
            "raw_bytes": len(raw_bytes),
            "encrypted_bytes": len(token),
            "sha256": sha,
            "created_at_utc": utc_now_iso(),
        }
    finally:
        tmp_sqlite.unlink(missing_ok=True)


def decrypt_backup(
    *,
    encrypted_path: Path | str,
    output_sqlite_path: Path | str,
    passphrase: str,
) -> Path:
    """Decrypt and decompress a backup created by `create_encrypted_backup`."""
    token = Path(encrypted_path).read_bytes()
    gz_bytes = Fernet(_derive_fernet_key(passphrase)).decrypt(token)
    raw_bytes = gzip.decompress(gz_bytes)
    out = Path(output_sqlite_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw_bytes)
    return out


# ----------------------------------------------------------------------
# 3. Multi-Channel Webhook & Email Alert Dispatcher
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AlertConfig:
    slack_webhook_url: str = ""
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""

    @classmethod
    def from_env(cls) -> AlertConfig:
        return cls(
            slack_webhook_url=os.getenv("KALSHI_SLACK_WEBHOOK_URL", "").strip(),
            discord_webhook_url=os.getenv("KALSHI_DISCORD_WEBHOOK_URL", "").strip(),
            telegram_bot_token=os.getenv("KALSHI_TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_chat_id=os.getenv("KALSHI_TELEGRAM_CHAT_ID", "").strip(),
            smtp_host=os.getenv("KALSHI_ALERT_SMTP_HOST", "").strip(),
            smtp_port=int(os.getenv("KALSHI_ALERT_SMTP_PORT", "587") or 587),
            smtp_user=os.getenv("KALSHI_ALERT_SMTP_USER", "").strip(),
            smtp_password=os.getenv("KALSHI_ALERT_SMTP_PASSWORD", "").strip(),
            email_from=os.getenv("KALSHI_ALERT_EMAIL_FROM", "").strip(),
            email_to=os.getenv("KALSHI_ALERT_EMAIL_TO", "").strip(),
        )


class AlertDispatcher:
    """Sends structured operational alerts to Slack, Discord, Telegram, and/or Email."""

    def __init__(
        self,
        config: AlertConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or AlertConfig.from_env()
        self._http = http_client

    def _post_json(self, url: str, payload: dict[str, Any]) -> bool:
        try:
            if self._http is not None:
                r = self._http.post(url, json=payload, timeout=8.0)
            else:
                r = httpx.post(url, json=payload, timeout=8.0)
            return 200 <= r.status_code < 300
        except Exception as exc:
            logger.warning("Alert webhook POST failed (%s): %s", url[:40], exc)
            return False

    def send(
        self,
        *,
        category: str,  # SAFETY_STOP, API_ERROR, STALE_FEED, DRAWDOWN_ALERT, DAILY_DIGEST
        title: str,
        message: str,
        severity: str = "INFO",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, bool]:
        """Dispatch alert across every configured channel, returning per-channel delivery booleans."""
        ts = utc_now_iso()
        meta_line = f"\nMetadata: `{json.dumps(metadata, sort_keys=True)}`" if metadata else ""
        full_text = f"[{severity}] [{category}] {title}\n{message}{meta_line}\nTime: {ts}"
        results: dict[str, bool] = {}

        if self.config.slack_webhook_url:
            results["slack"] = self._post_json(self.config.slack_webhook_url, {"text": full_text})

        if self.config.discord_webhook_url:
            results["discord"] = self._post_json(self.config.discord_webhook_url, {"content": full_text[:1950]})

        if self.config.telegram_bot_token and self.config.telegram_chat_id:
            tg_url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"
            results["telegram"] = self._post_json(
                tg_url,
                {"chat_id": self.config.telegram_chat_id, "text": full_text[:4000]},
            )

        if self.config.smtp_host and self.config.email_from and self.config.email_to:
            try:
                msg = EmailMessage()
                msg["Subject"] = f"[KalshiWeather:{severity}] {category}: {title}"
                msg["From"] = self.config.email_from
                msg["To"] = self.config.email_to
                msg.set_content(full_text)
                with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port, timeout=10.0) as srv:
                    srv.starttls()
                    if self.config.smtp_user and self.config.smtp_password:
                        srv.login(self.config.smtp_user, self.config.smtp_password)
                    srv.send_message(msg)
                results["email"] = True
            except Exception as exc:
                logger.warning("Alert email delivery failed: %s", exc)
                results["email"] = False

        return results


# ----------------------------------------------------------------------
# 4. Lightweight Status Dashboard (JSON + Static HTML)
# ----------------------------------------------------------------------
def generate_status_dashboard(
    db_path: Path | str,
    *,
    trading_env: str = "demo",
    check_clock: bool = False,
) -> dict[str, Any]:
    """Build a compact operational status snapshot for CLI or web dashboard rendering."""
    env = trading_env.strip().lower()
    with WeatherStorage(db_path) as st:
        snap_row = st.conn.execute(
            """
            SELECT * FROM demo_account_snapshots
            WHERE trading_env = ?
            ORDER BY snapshot_ts DESC LIMIT 1
            """,
            (env,),
        ).fetchone()
        latest_snap = dict(snap_row) if snap_row else None
        loss_info = st.effective_daily_loss_today_dollars(trading_env=env)
        freshness = st.get_latest_data_freshness()
        quarantined = sorted(get_quarantined_stations(st.conn))
        pending_intents = len(st.get_pending_order_intents(trading_env=env))
        orders_hr = st.count_demo_orders_last_hour(trading_env=env)
        markouts = st.load_live_fill_markouts(trading_env=env, limit=200)

    clock = check_clock_sync(allow_http_fallback=check_clock) if check_clock else None
    return {
        "generated_at_utc": utc_now_iso(),
        "trading_env": env,
        "latest_account": latest_snap,
        "daily_loss": loss_info,
        "freshness": freshness,
        "orders_last_hour": orders_hr,
        "pending_order_intents": pending_intents,
        "quarantined_stations": quarantined,
        "live_markout_records": len(markouts),
        "clock_sync": clock.__dict__ if clock is not None else None,
    }


def render_status_html(dashboard: dict[str, Any]) -> str:
    """Render operational status dashboard into a self-contained zero-JS HTML status page."""
    acct = dashboard.get("latest_account") or {}
    loss = dashboard.get("daily_loss") or {}
    fresh = dashboard.get("freshness") or {}
    env = html.escape(str(dashboard.get("trading_env") or "demo").upper())
    bal = float(acct.get("balance_dollars") or 0.0)
    pv = float(acct.get("portfolio_value_dollars") or 0.0)
    eq = bal + pv
    eff_loss = float(loss.get("effective_daily_loss_dollars") or 0.0)
    dd = float(loss.get("intraday_mtm_drawdown_dollars") or 0.0)
    q_str = ", ".join(dashboard.get("quarantined_stations") or []) or "None"
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Kalshi Weather Bot — {env} Status</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#111}"
        ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.card{border:1px solid #ddd;border-radius:8px;padding:12px}"
        ".k{font-size:12px;color:#666;text-transform:uppercase}.v{font-size:20px;font-weight:600;margin-top:4px}</style>"
        f"</head><body><h1>Kalshi Weather Bot ({env})</h1>"
        f"<p>Updated: <code>{html.escape(str(dashboard.get('generated_at_utc')))}</code></p>"
        "<div class='grid'>"
        f"<div class='card'><div class='k'>Total Equity</div><div class='v'>${eq:,.2f}</div></div>"
        f"<div class='card'><div class='k'>Effective Daily Loss / MTM DD</div><div class='v'>${eff_loss:,.2f} / ${dd:,.2f}</div></div>"
        f"<div class='card'><div class='k'>Orders (Last Hr) / Pending Intents</div><div class='v'>{dashboard.get('orders_last_hour', 0)} / {dashboard.get('pending_order_intents', 0)}</div></div>"
        f"<div class='card'><div class='k'>ASOS Obs Age</div><div class='v'>{fresh.get('obs_age_minutes')}m</div></div>"
        f"<div class='card'><div class='k'>Ensemble Forecast Age</div><div class='v'>{fresh.get('forecast_age_hours')}h</div></div>"
        f"<div class='card'><div class='k'>Quarantined Stations</div><div class='v'>{html.escape(q_str)}</div></div>"
        "</div></body></html>"
    )
