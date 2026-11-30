# Deploying InvestIQ on a server

The bot runs as one long-lived container (`trader`) started with Docker Compose. State lives in two host folders: `data/` (read and write) and `models/` (read-only). Nothing else is stored in the container.

The default service runs `trade --strategy rebalance --dry-run`: it decides and logs the planned orders and submits none. Switch to paper trading only after you have read the dry-run logs.

## Server prerequisites

- Linux host with Docker Engine and the Compose plugin (`docker compose version` works).
- A non-root deploy user that is a member of the `docker` group. Do not run the bot as root.
- Time sync enabled (`timedatectl` shows `System clock synchronized: yes`). The engine and the heartbeat check compare timestamps.
- `sqlite3` on the host, for the backup cron job.
- Outbound HTTPS to Alpaca and, if you use alerts, to Telegram. The container publishes no ports.

## First deploy

Clone the repository as the deploy user.

```
git clone https://github.com/<your-account>/InvestIQ.git
```

```
cd InvestIQ
```

Create the data and models folders. The container runs as the user in `INVESTIQ_UID` and `INVESTIQ_GID` (default 10001), so the folders must belong to that user. The simplest setup is to run the container as the deploy user.

```
mkdir -p data models backups
```

Create `.env` with mode 600 before writing any key into it.

```
install -m 600 .env.example .env
```

Edit `.env` and set at least these values. The risk limits are required in paper mode too; see `.env.example` for each name.

```
INVESTIQ_SYMBOLS=AAPL,MSFT
INVESTIQ_UID=1000
INVESTIQ_GID=1000
APCA_API_KEY_ID=your paper key id
APCA_API_SECRET_KEY=your paper secret
TRADING_MODE=paper
RISK_ALLOWED_SYMBOLS=AAPL,MSFT
```

Use the output of `id -u` and `id -g` for `INVESTIQ_UID` and `INVESTIQ_GID`. Every symbol in `INVESTIQ_SYMBOLS` must also be in `RISK_ALLOWED_SYMBOLS`.

Keep the local-only files out of `git status`.

```
printf '%s\n' compose.override.yaml backups >> .git/info/exclude
```

Build the image.

```
docker compose build
```

Check the configuration without trading. This prints mode, halt state, STOP file, heartbeat age, pending orders and last equity. It does not call the broker.

```
docker compose run --rm trader live status
```

Download the bars and build the dataset once, so the strategy has data.

```
docker compose --profile tools run --rm data-download
```

```
docker compose --profile tools run --rm features-build
```

Start the dry run and watch the log.

```
docker compose up -d trader
```

```
docker compose logs -f trader
```

The first line of the log shows the mode, strategy, symbols and `DRY RUN, no orders sent`.

## Switching from dry run to paper

Create `compose.override.yaml` next to `compose.yaml`. A `command` in the override replaces the one in `compose.yaml`, so repeat the full command without `--dry-run`.

```
services:
  trader:
    command: trade --strategy rebalance --symbols ${INVESTIQ_SYMBOLS:?set INVESTIQ_SYMBOLS in .env}
```

Recreate the container.

```
docker compose up -d trader
```

The first log line now ends with `orders ARE sent`. `TRADING_MODE=paper` keeps the orders on the Alpaca paper account. Live trading with real money also needs `--i-understand-live` in the command and `TRADING_MODE=live`; this guide does not cover it.

To go back to the dry run, delete `compose.override.yaml` and run `docker compose up -d trader` again.

## Kill switch

Stop trading at once and cancel all open orders.

```
docker compose run --rm trader live kill
```

Also close every open position.

```
docker compose run --rm trader live kill --flatten
```

The command writes the STOP file, halts the store and sends an alert. A running engine stops on its next tick. If the output says `NOT DONE at the broker`, check the account in the Alpaca dashboard by hand.

## Resume after a kill or halt

Read why trading stopped.

```
docker compose run --rm trader live status
```

Clear the halt once you have fixed the cause.

```
docker compose run --rm trader live resume --yes
```

Resume does not start trading. The `trader` container restarts the loop only if it is not running.

```
docker compose up -d trader
```

## Monitoring

The image has a health check that runs `investiq live check-heartbeat --max-age-minutes 90` every 15 minutes. It reports healthy when the market is closed. `docker compose ps` shows the result.

For an alert that does not depend on the container, install the cron jobs in `deploy/crontab.example`. Edit `INVESTIQ_DIR` first.

```
crontab deploy/crontab.example
```

The file has the heartbeat check on weekdays during US market hours (UTC, both DST offsets), the daily data refresh and the daily SQLite backup with 30-day retention.

## Backups and restore test

The cron job writes `backups/investiq-YYYY-MM-DD.sqlite` using `sqlite3 .backup`, which is safe while the trader runs. Run one by hand to test it.

```
sqlite3 data/live/investiq.sqlite ".backup 'backups/investiq-manual.sqlite'"
```

Check that the copy is readable and intact.

```
sqlite3 backups/investiq-manual.sqlite "PRAGMA integrity_check;"
```

Test a restore on a copy, never on the live file first. Stop the trader before a real restore.

```
docker compose stop trader
```

```
cp backups/investiq-manual.sqlite data/live/investiq.sqlite
```

```
docker compose run --rm trader live status
```

```
docker compose up -d trader
```

If the live database has `-wal` or `-shm` files next to it, delete them before copying a backup over it. The engine reconciles with the broker on startup, so a slightly old backup is corrected from the account state.

Copy `backups/` off the server regularly. It is not pushed anywhere by this setup.

## Upgrading

Pull the new code, rebuild and restart. The engine reconciles with the broker on startup.

```
git pull --ff-only
```

```
docker compose build
```

```
docker compose up -d trader
```

```
docker compose logs --tail 50 trader
```

If the new version misbehaves, run the kill switch first, then check out the previous commit and rebuild.
